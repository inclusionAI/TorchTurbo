"""CPU contracts for the small DeepSeek V4.1 text model."""

import copy
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from torchturbo.engine.config import ActivationCheckpointingConfig, EngineConfig
from torchturbo.models import get_model
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata

from .helpers import packed_batch


def test_packed_kl_does_not_request_ce_mask_or_loss_hook(config):
    config.text_config.indexer_kl_loss_coeff = 0.25
    model = TurboDeepseekV41ForCausalLM(config).eval()
    batch = packed_batch()
    assert "loss_mask" not in model.on_prepare_inputs(batch)
    labels = batch.pop("labels")
    with torch.no_grad():
        outputs = model(**model.on_prepare_inputs(batch))
    assert type(outputs) is CausalLMOutputWithPast
    model.train()
    assert not hasattr(model, "on_lm_loss")
    assert "loss_mask" not in model.on_prepare_inputs(dict(batch, labels=labels))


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


def test_bf16_hf_head_round_trip(config, model_path):
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model.save_pretrained(model_path)
    restored = AutoModelForCausalLM.from_pretrained(model_path, dtype="auto")
    assert restored.head.weight.dtype is torch.bfloat16
    assert restored.layers[0].hc_attn_fn.dtype is torch.float32
    output = restored(**restored.on_prepare_inputs(packed_batch()))
    assert output.logits.dtype is torch.bfloat16
    assert output.loss.dtype is torch.float32


def test_sft_generation_metadata_without_generation(model):
    assert model.generation_config.use_cache is False
    assert not model.can_generate()
    with pytest.raises(NotImplementedError, match="generation"):
        model.generate(input_ids=torch.tensor([[4, 5, 6]]), max_new_tokens=1)
    with pytest.raises(NotImplementedError, match="generation"):
        model.generate(custom_generate=lambda **kwargs: pytest.fail("Generation was dispatched."))


@pytest.mark.parametrize("with_positions", [False, True])
def test_sp1_packing_matches_samples_and_updates(model, with_positions):
    reference = copy.deepcopy(model)
    packed_optim = torch.optim.SGD(model.parameters(), lr=0.01)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=0.01)
    batch = packed_batch(tail=True)
    if with_positions:
        batch["position_ids"] = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 0]])
    prepared = model.on_prepare_inputs(batch)
    assert ("position_ids" in batch) == with_positions
    segments = PackedAttentionMetadata.from_boundaries(prepared["cu_seq_lens_q"], 9).segment_ids
    assert segments.tolist() == [[1, 1, 1, 1, 1, 2, 2, 2, 0]]
    assert prepared["position_ids"].tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 0]]

    with torch.no_grad():
        packed_hash = model.engram_hash(batch["input_ids"], segments)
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


@pytest.mark.parametrize("key", ["pixel_values", "images", "use_cache"])
def test_rejects_non_sft_inputs(model, key):
    with pytest.raises(NotImplementedError):
        model(input_ids=torch.tensor([[4, 5]]), **{key: True})


def test_empty_images_preserve_packed_text(model):
    inputs = model.on_prepare_inputs(packed_batch(tail=True))
    torch.testing.assert_close(model(**inputs, images=None).logits, model(**inputs).logits, rtol=0, atol=0)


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


def test_reuse_layer_requires_same_compression_ratio_as_kv_source(config):
    config.text_config.compress_ratios = [0, 2, 4]
    with pytest.raises(ValueError, match="Layer 2.*ratio"):
        AutoModelForCausalLM.from_config(config)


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
                with patch("torch.polar", wraps=torch.polar) as polar:
                    output = model(**inputs)
                    # Two local phase tables and one block table per KV source.
                    assert polar.call_count == 2 + len(text.kv_source_layer_ids)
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


@pytest.mark.parametrize("ratio", [2, 4])
def test_implicit_packed_positions_are_causal(config, ratio):
    text = config.text_config
    text.compress_ratios = [0, ratio, ratio]
    text.engram_layer_ids = text.engram_num_embeddings = []
    torch.manual_seed(1806)
    model = AutoModelForCausalLM.from_config(config)
    ids = torch.arange(4, 13).repeat(2, 1)
    start = ratio - 1
    segments = torch.tensor([[1] * start + [2] * (9 - start), [1] * 5 + [2] * 3 + [0]])
    positions = torch.tensor([list(range(start)) + list(range(9 - start)), [0, 1, 2, 3, 4, 0, 1, 2, 0]])
    logits = model(input_ids=ids, attention_mask=segments).logits
    grad = torch.autograd.grad(logits[0, start].sum(), model.embed.weight)[0]
    assert torch.count_nonzero(grad[ids[0, start + 1]]) == 0
    explicit = model(input_ids=ids, attention_mask=segments, position_ids=positions).logits
    torch.testing.assert_close(logits, explicit, atol=0, rtol=0)
    ids[0, start + 1] = 13
    changed = model(input_ids=ids, attention_mask=segments).logits
    torch.testing.assert_close(logits[0, :start + 1], changed[0, :start + 1], atol=0, rtol=0)


@pytest.mark.parametrize("ratios", [[0, 2, 1], [0, 1, 2]])
def test_kv_source_cannot_reuse_topk_at_a_different_ratio(config, ratios):
    text = config.text_config
    text.compress_ratios = ratios
    text.kv_source_layer_ids = [1, 2]
    with pytest.raises(ValueError, match="layer 2.*ratio"):
        AutoModelForCausalLM.from_config(config)

    text.index_source_layer_ids = [1, 2]
    model = AutoModelForCausalLM.from_config(config)
    ids = torch.arange(4, 12).view(1, -1)
    segments = torch.tensor([[1] * 4 + [2] * 4])
    expected = model(input_ids=ids, attention_mask=segments).logits
    ids[:, :4] += 8
    actual = model(input_ids=ids, attention_mask=segments).logits
    torch.testing.assert_close(actual[:, 4:], expected[:, 4:], atol=0, rtol=0)

    text.candidate_source_layer_id = 1
    with pytest.raises(ValueError, match="candidate.*ratio"):
        AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize("source,kv_sources", [(2, [1]), (3, [1, 3]), (0, [0, 1])])
def test_candidates_require_a_compressed_full_layer(config, source, kv_sources):
    config.text_config.kv_source_layer_ids = kv_sources
    config.text_config.index_source_layer_ids = [1, source]
    config.text_config.candidate_source_layer_id = source
    with pytest.raises(ValueError, match="candidate_source_layer_id"):
        AutoModelForCausalLM.from_config(config)


def test_indexer_selects_highest_scoring_causal_same_sample_block(model):
    indexer = model.layers[1].attn.indexer
    indexer.index_topk = 1
    q = torch.zeros((1, 8, 2, 4))
    q[..., 0] = 1
    weights = torch.tensor([1.0, 0.5]).expand(1, 8, 2)
    keys = torch.zeros((1, 3, 4))
    keys[0, :, 0] = torch.tensor([1.0, 3.0, 2.0])
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 8], dtype=torch.int32), 8)
    selection, _ = indexer._select_blocks(q, weights, keys, None, metadata)
    torch.testing.assert_close(selection.flatten(), torch.tensor([-1, 0, 0, 1, 1, -1, 2, 2]),
                               atol=0, rtol=0)


def test_indexer_pads_when_candidate_pool_has_fewer_blocks_than_topk(model):
    indexer = model.layers[1].attn.indexer
    indexer.index_topk = 3
    q = torch.ones(1, 8, 2, 4)
    weights = torch.ones(1, 8, 2)
    keys = torch.arange(1.0, 5.0).view(1, 4, 1).expand(1, 4, 4)
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 8], dtype=torch.int32), 8)
    candidates = torch.zeros(1, 8, 4, dtype=torch.bool)
    candidates[:, 3:, [1, 3]] = True

    selected, _ = indexer._select_blocks(q, weights, keys, candidates, metadata)

    valid = selected >= 0
    assert candidates.gather(-1, selected.clamp_min(0))[valid].all()
    assert (selected[~valid] == -1).all()
    assert (selected[:, :3] == -1).all()
    assert selected[0, 3, valid[0, 3]].tolist() == [1]
    assert selected[0, -1, valid[0, -1]].tolist() == [1, 3]


@pytest.mark.parametrize("slots,sink_value", [(1, 100.0), (1, -100.0), (72, 0.0), (72, 6.0)])
def test_attention_sink_matches_joint_softmax(model, slots, sink_value):
    attention = model.layers[0].attn.inner_attention_ops
    q = torch.ones(1, 2, 1, 8, requires_grad=True)
    kv = torch.linspace(-1, 1, slots * 8).reshape(1, slots, 8).requires_grad_()
    sink = torch.tensor([sink_value], requires_grad=True)
    picks = torch.stack((torch.arange(slots), torch.full((slots,), -1))).unsqueeze(0)
    actual = attention(q, kv, picks, None, None, sink)

    scores = kv[0].double() @ q[0, 0, 0].double() / (8 ** 0.5)
    probs = torch.cat((scores, sink.double())).softmax(0)
    expected = probs[:-1] @ kv[0].double()
    torch.testing.assert_close(actual[0, 0, 0], expected.float(), atol=2e-6, rtol=2e-5)
    assert torch.count_nonzero(actual[:, 1]) == 0
    inputs = (q, kv, sink)
    for grad, ref in zip(torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)):
        torch.testing.assert_close(grad, ref, atol=3e-6, rtol=3e-5)
