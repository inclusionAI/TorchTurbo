"""CPU contracts for the small DeepSeek V4.1 text model."""

import copy
from contextlib import ExitStack

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig
from torchturbo.models import get_model
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM


def packed_batch(tail=False):
    tokens = [[4, 5, 6, 7, 8, 9, 10, 11]]
    if tail:
        tokens[0].append(2)
    ids = torch.tensor(tokens, dtype=torch.long)
    cu = torch.tensor([0, 5, 8], dtype=torch.int32)
    return {
        "input_ids": ids, "labels": ids.clone(),
        "cu_seq_lens_q": cu, "cu_seq_lens_k": cu,
        "max_length_q": 5, "max_length_k": 5,
    }


def test_registration_and_hf_round_trip(model, model_path):
    assert get_model("deepseek_v41") is TurboDeepseekV41ForCausalLM
    assert type(model) is TurboDeepseekV41ForCausalLM
    model.save_pretrained(model_path)
    reloaded = AutoModelForCausalLM.from_pretrained(model_path)
    assert type(AutoConfig.from_pretrained(model_path)) is DeepseekV41Config
    assert reloaded.config.text_config.rope_factor == 2.0
    assert reloaded.config.text_config.original_max_position_embeddings == 32
    assert model.state_dict().keys() == reloaded.state_dict().keys()
    for name, weight in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[name], weight, rtol=0, atol=0)
    assert not reloaded.layers[1].engram.embed.weight.requires_grad
    assert not reloaded.layers[1].attn.indexer.wq_b.weight.requires_grad


def test_sft_generation_metadata_without_generation(model):
    assert model.generation_config.use_cache is False
    assert not model.can_generate()
    with pytest.raises(NotImplementedError, match="generation"):
        model.generate(input_ids=torch.tensor([[4, 5, 6]]), max_new_tokens=1)
    with pytest.raises(NotImplementedError, match="generation"):
        model.generate(custom_generate=lambda **kwargs: pytest.fail("Generation was dispatched."))


def test_sp1_packing_matches_samples_and_updates(model):
    reference = copy.deepcopy(model)
    packed_optim = torch.optim.SGD(model.parameters(), lr=0.01)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=0.01)
    batch = packed_batch(tail=True)
    prepared = model.on_prepare_inputs(batch)
    assert prepared["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 2, 2, 2, 0]]
    assert prepared["position_ids"].tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 0]]

    with torch.no_grad():
        packed_hash = model.engram_hash(batch["input_ids"], prepared["attention_mask"])
        for start, end in ((0, 5), (5, 8)):
            sample = batch["input_ids"][:, start:end]
            sample_hash = model.engram_hash(sample, torch.ones_like(sample))
            torch.testing.assert_close(packed_hash[:, start:end], sample_hash, rtol=0, atol=0)

    original = {name: param.detach().clone() for name, param in model.named_parameters()}
    for _ in range(2):
        packed_optim.zero_grad()
        ref_optim.zero_grad()
        packed = model(**prepared)
        first, second = (batch["input_ids"][:, start:end] for start, end in ((0, 5), (5, 8)))
        out_first = reference(input_ids=first, labels=first)
        out_second = reference(input_ids=second, labels=second)
        mean = (4 * out_first.loss + 2 * out_second.loss) / 6
        torch.testing.assert_close(
            packed.logits[:, :8], torch.cat((out_first.logits, out_second.logits), dim=1),
            atol=2e-6, rtol=2e-5,
        )
        torch.testing.assert_close(packed.loss, mean, atol=2e-6, rtol=2e-5)
        packed.loss.backward()
        mean.backward()
        for (name, param), (_, other) in zip(model.named_parameters(), reference.named_parameters()):
            if param.requires_grad:
                assert param.grad is not None, name
                assert torch.isfinite(param.grad).all(), name
                torch.testing.assert_close(param.grad, other.grad, atol=3e-6, rtol=3e-5, msg=name)
            else:
                assert param.grad is None, name
        packed_optim.step()
        ref_optim.step()
        for (name, param), (_, other) in zip(model.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(param, other, atol=2e-6, rtol=2e-5, msg=name)
            if not param.requires_grad:
                torch.testing.assert_close(param, original[name], rtol=0, atol=0)
    for name in ("layers.1.engram.wkv.weight", "layers.1.attn.compressor.wkv.weight"):
        assert not torch.equal(model.get_parameter(name), original[name]), name


@pytest.mark.parametrize("invalid", ["query-key", "positions", "length", "mask"])
def test_rejects_invalid_packing(model, invalid):
    batch = packed_batch()
    if invalid == "query-key":
        batch["cu_seq_lens_k"] = torch.tensor([0, 4, 8], dtype=torch.int32)
    elif invalid == "positions":
        batch["position_ids"] = torch.arange(8).unsqueeze(0)
    elif invalid == "length":
        batch["max_length_q"] = 8
    else:
        batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    with pytest.raises(ValueError):
        model.on_prepare_inputs(batch)


@pytest.mark.parametrize("key", ["pixel_values", "use_cache"])
def test_rejects_non_sft_inputs(model, key):
    with pytest.raises(NotImplementedError):
        model(input_ids=torch.tensor([[4, 5]]), **{key: True})


def test_zero_complete_compression_blocks(model):
    batch = {"input_ids": torch.tensor([[4, 5, 2]]), "attention_mask": torch.tensor([[1, 2, 0]])}
    output = model(**batch, position_ids=torch.zeros_like(batch["input_ids"]))
    assert torch.isfinite(output.logits).all()


def test_tied_weights_round_trip(config, model_path):
    config.tie_word_embeddings = True
    model = AutoModelForCausalLM.from_config(config)
    assert model.head.weight is model.embed.weight
    model.save_pretrained(model_path)
    reloaded = AutoModelForCausalLM.from_pretrained(model_path)
    assert reloaded.head.weight is reloaded.embed.weight
    torch.testing.assert_close(reloaded.embed.weight, model.embed.weight, rtol=0, atol=0)


@pytest.mark.parametrize("field,value", [
    ("compress_ratios", [2]), ("n_shared_experts", 0), ("gate_temp", 0.0),
])
def test_rejects_invalid_model_config(config, field, value):
    setattr(config.text_config, field, value)
    with pytest.raises(ValueError):
        AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize("ratio", [2, 4])
def test_compressor_matches_independent_complete_block_reference(config, ratio):
    from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Compressor

    torch.manual_seed(1806)
    module = DeepseekV41Compressor(config.text_config, ratio)
    x = torch.randn(1, 9, config.text_config.hidden_size, requires_grad=True)
    segments = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 2, 0]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 0]])

    expected_inputs = [t.detach().clone().requires_grad_() for t in (
        x, module.wkv.weight, module.wgate.weight, module.norm.weight,
    )]
    ref_x, wkv, gate, norm = expected_inputs
    reference_blocks = []
    for start, end in ((0, 5), (5, 8)):
        for offset in range(start, end - ratio + 1, ratio):
            block = ref_x[0, offset:offset + ratio]
            kv = block @ wkv.T
            scores = block @ gate.T
            latent = (kv * scores.softmax(dim=0)).sum(dim=0)
            variance = latent.square().mean() + config.text_config.rms_norm_eps
            reference_blocks.append((latent * torch.rsqrt(variance)) * norm)
    expected = torch.stack(reference_blocks).unsqueeze(0)
    actual = module(x, segments, positions)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    expected_grads = torch.autograd.grad(expected.square().sum(), expected_inputs)
    actual_grads = torch.autograd.grad(actual.square().sum(), (
        x, module.wkv.weight, module.wgate.weight, module.norm.weight,
    ))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-6, rtol=2e-5)


def test_kv_source_without_own_indexer(config):
    config.text_config.index_source_layer_ids = []
    model = AutoModelForCausalLM.from_config(config)
    sample = torch.tensor([[4, 5, 6, 7]])
    output = model(input_ids=sample, labels=sample)
    assert torch.isfinite(output.loss)
    assert torch.isfinite(output.logits).all()


def test_reentrant_checkpointing_rejected_before_training(model, config):
    with pytest.raises(NotImplementedError, match="non-reentrant"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    assert not model.is_gradient_checkpointing

    engine = EngineConfig(activation_checkpointing=ActivationCheckpointingConfig(use_reentrant=True))
    with pytest.raises(NotImplementedError, match="non-reentrant"):
        with TurboDeepseekV41ForCausalLM.init_context(config, engine):
            pass


@pytest.mark.parametrize("kwargs", [None, {}, {"preserve_rng_state": False}, {"use_reentrant": False}])
def test_shared_kv_replay_and_consumer_gradients(config, kwargs):
    text = config.text_config
    text.num_hidden_layers = 6
    text.compress_ratios = [0, 2, 2, 2, 2, 2]
    text.kv_source_layer_ids = [1, 4]
    text.index_source_layer_ids = [1, 2, 4]
    text.candidate_source_layer_id = 1
    text.candidate_block_size = 1
    text.candidate_topk_blocks = 2
    text.index_topk = 1
    torch.manual_seed(1806)
    model = AutoModelForCausalLM.from_config(config).train()
    inputs = model.on_prepare_inputs(packed_batch(tail=True))

    def isolate_consumer(_layer, args):
        # Only shared KV can carry gradients back across this boundary.
        return args[0].detach(), args[1].detach(), *args[2:]

    def run():
        model.zero_grad(set_to_none=True)
        states = []

        def observe(_layer, _args, output):
            states.append(output[2])

        with model.layers[3].register_forward_pre_hook(isolate_consumer):
            with ExitStack() as hooks:
                for layer in model.layers:
                    hooks.enter_context(layer.register_forward_hook(observe))
                output = model(**inputs)
            output.loss.backward()

        source, reindex, consumer, next_source = states[1:5]
        assert source.candidates is not None and source.index_k is not None
        assert source.compress_kv is reindex.compress_kv
        assert source.index_k is reindex.index_k
        assert source.topk_idxs is not reindex.topk_idxs
        assert consumer is reindex
        assert next_source.compress_kv is not source.compress_kv
        assert next_source.candidates is source.candidates
        compressor = model.layers[1].attn.compressor
        for weight in (compressor.wkv.weight, compressor.wgate.weight):
            assert weight.grad is not None and torch.count_nonzero(weight.grad)
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        return output.logits.detach(), output.loss.detach(), grads

    expected = run()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    torch.testing.assert_close(run(), expected, rtol=0, atol=0)
