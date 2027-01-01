"""CPU checks for Ling 3.3 Flash checkpoints, packed execution and training hooks."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from torchturbo.models.ling3_3_flash import csa
from torchturbo.models.ling3_3_flash import model as ling_model
from torchturbo.models.ling3_3_flash import modeling_bailing_moe_v3_3 as standard
from torchturbo.models.ling3_3_flash.model import (
    Ling33FlashMultiLatentAttention,
    TurboLing33FlashForConditionalGeneration,
)

from .fixtures import make_variant_vlm_config

INPUT_IDS = torch.tensor([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]])
CU_SEQ_LENS = torch.tensor([0, 5, 16], dtype=torch.int32)


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_standard_checkpoint_and_single_sequence_logits(hybrid, weighted):
    config = make_variant_vlm_config("realistic", hybrid=hybrid, index_weighted_pooling=weighted)
    standard_model = standard.BailingMoeV3VLForConditionalGeneration(config).float().eval()
    model = TurboLing33FlashForConditionalGeneration(config).float().eval()
    assert isinstance(model, standard.BailingMoeV3VLForConditionalGeneration)
    assert isinstance(model.model, standard.BailingMoeV3VLModel)
    for layer in model.model.layers:
        assert isinstance(layer, standard.BailingMoeV3DecoderLayer)
        if layer.attention_layer_type == "attention":
            assert isinstance(layer.attention, standard.BailingMoeV3MultiLatentAttention)
            assert isinstance(layer.attention.indexer, standard.BailingCSAIndexer)
        else:
            assert isinstance(layer.attention, standard.BailingMoeV3KimiDeltaAttention)
    model.load_state_dict(standard_model.state_dict(), strict=True)
    with torch.no_grad():
        expected = standard_model(input_ids=INPUT_IDS).logits
        actual = model(
            input_ids=INPUT_IDS, cu_seq_lens_q=torch.tensor([0, 16], dtype=torch.int32)
        ).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("variant", ["realistic", "non_interleave"])
def test_tiny_model_cpu_forward_backward(monkeypatch, variant, hybrid):
    torch.manual_seed(11 + len(variant) + int(hybrid))
    config = make_variant_vlm_config(variant, hybrid=hybrid)
    model = TurboLing33FlashForConditionalGeneration(config).float().train()

    class NoDispatch:
        def __getattr__(self, name):
            raise AssertionError(f"reference forward must not dispatch {name}")

    monkeypatch.setattr(csa, "ops", NoDispatch())
    attentions = [
        layer.attention
        for layer in model.model.layers
        if isinstance(layer.attention, Ling33FlashMultiLatentAttention)
    ]
    assert attentions
    for attention in attentions:
        assert isinstance(attention.indexer, csa.Ling33FlashCompressedSparseIndexer)
        assert attention.forward.__func__ is Ling33FlashMultiLatentAttention.forward

    logits = model(input_ids=INPUT_IDS.clone(), cu_seq_lens_q=CU_SEQ_LENS).logits
    assert logits.shape == (1, INPUT_IDS.shape[1], config.text_config.vocab_size)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), INPUT_IDS.reshape(-1))
    assert torch.isfinite(loss), loss
    loss.backward()

    params = dict(model.named_parameters())
    text_config = config.text_config
    last_layer = text_config.num_hidden_layers - 1
    attention_prefix = f"model.layers.{last_layer}.attention."
    assert params[attention_prefix + "w_kc"].shape == (
        text_config.num_attention_heads,
        text_config.qk_nope_head_dim,
        text_config.kv_lora_rank,
    )
    assert params[attention_prefix + "w_vc"].shape == (
        text_config.num_attention_heads,
        text_config.kv_lora_rank,
        text_config.v_head_dim,
    )
    required = ["dense.weight", "w_kc", "w_vc"]
    required.append("q_proj.weight" if text_config.q_lora_rank is None else "q_b_proj.weight")
    if text_config.gated_attention_proj_granularity_type is not None:
        required.append("g_proj.weight")
    for suffix in required:
        grad = params[attention_prefix + suffix].grad
        assert grad is not None, f"missing gradient for {attention_prefix}{suffix}"
    for name, parameter in params.items():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("gap, second_label", [(2, 1), (0, 2)])
def test_attention_mask_matches_independent_samples(hybrid, gap, second_label):
    torch.manual_seed(53)
    model = TurboLing33FlashForConditionalGeneration(make_variant_vlm_config(hybrid=hybrid))
    mask = torch.tensor([[0] + [1] * 5 + [0] * gap + [second_label] * (9 - gap) + [0]])
    weight = model.get_input_embeddings().weight
    outputs = model(input_ids=INPUT_IDS, attention_mask=mask, output_hidden_states=True)
    first = model(input_ids=INPUT_IDS[:, 1:6], output_hidden_states=True)
    second = model(input_ids=INPUT_IDS[:, 6 + gap : -1], output_hidden_states=True)
    valid = mask[0].bool()
    for packed_state, left, right in zip(
        outputs.hidden_states, first.hidden_states, second.hidden_states, strict=True
    ):
        torch.testing.assert_close(packed_state[:, valid], torch.cat([left, right], dim=1))
    actual = outputs.logits[:, valid]
    expected = torch.cat([first.logits, second.logits], dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual_grad, = torch.autograd.grad(actual.square().sum(), weight)
    expected_grad, = torch.autograd.grad(expected.square().sum(), weight)
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-5, rtol=2e-5)


def test_packed_lengths_take_precedence_over_attention_mask():
    model = TurboLing33FlashForConditionalGeneration(make_variant_vlm_config(hybrid=True)).eval()
    with torch.no_grad():
        expected = model(input_ids=INPUT_IDS, cu_seq_lens_q=CU_SEQ_LENS).logits
        actual = model(
            input_ids=INPUT_IDS, cu_seq_lens_q=CU_SEQ_LENS, attention_mask=torch.ones_like(INPUT_IDS)
        ).logits
    torch.testing.assert_close(actual, expected)


@pytest.fixture
def native_ops(monkeypatch):
    from torchturbo.ops import OpDispatcher, OpPolicy, registry
    from torchturbo.runtime.cpu import CpuRuntime

    native_ops = OpDispatcher(
        device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE
    )
    monkeypatch.setattr(csa, "ops", native_ops)
    monkeypatch.setattr(ling_model, "get_device_runtime", CpuRuntime)


def _model_with_freeze_policy(trainable, rules):
    from torchturbo.engine.config import FreezePolicy
    from torchturbo.engine.core import TorchTurboEngine

    config = make_variant_vlm_config(
        indexer_trainable=trainable, dsa_indexer_loss_coeff=0.1 if trainable else 0.0
    )
    model = TurboLing33FlashForConditionalGeneration(config).train()
    engine = object.__new__(TorchTurboEngine)
    engine._apply_freeze_policy(model, FreezePolicy.from_list(rules))
    return model


@pytest.mark.parametrize(
    "rule, layer",
    [("language_model", 0), ("model.layers.1.attention.indexer.**", 1)],
)
def test_frozen_trainable_indexer_fails_only_on_training_forward(native_ops, rule, layer):
    model = _model_with_freeze_policy(True, [rule])
    with torch.no_grad():
        model(input_ids=INPUT_IDS, cu_seq_lens_q=CU_SEQ_LENS)
    with pytest.raises(ValueError, match=rf"layers\.{layer}\.attention\.indexer.*freeze_policy"):
        model(input_ids=INPUT_IDS, cu_seq_lens_q=CU_SEQ_LENS)
    model.eval()(input_ids=INPUT_IDS, cu_seq_lens_q=CU_SEQ_LENS)


@pytest.mark.parametrize("trainable", [True, False])
def test_partial_freeze_or_disabled_indexer(native_ops, trainable):
    model = _model_with_freeze_policy(
        trainable, ["vision_tower", "model.layers.*.attention.indexer.wk.weight"]
    )
    logits = model(input_ids=INPUT_IDS, cu_seq_lens_q=CU_SEQ_LENS).logits
    logits.square().mean().backward()
    indexer = model.model.layers[0].attention.indexer
    assert indexer.wk.weight.grad is None
    assert (indexer.wq_b.weight.grad is not None) is trainable


@pytest.mark.parametrize("indexer_dtype", [torch.float32, torch.bfloat16])
def test_materialized_bf16_indexer_without_autocast(native_ops, indexer_dtype):
    torch.manual_seed(51)
    config = make_variant_vlm_config(
        index_weighted_pooling=True, indexer_trainable=True, dsa_indexer_loss_coeff=0.1,
    )
    model = TurboLing33FlashForConditionalGeneration(config).bfloat16().train()
    indexer = model.model.layers[0].attention.indexer
    indexer.k_norm.to(indexer_dtype)
    model.on_materialized()
    with torch.autocast("cpu", enabled=False):
        logits = model(input_ids=INPUT_IDS, cu_seq_lens_q=CU_SEQ_LENS).logits
        logits.float().square().mean().backward()
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()
    assert indexer.k_norm.weight.dtype == indexer.k_norm.bias.dtype == indexer_dtype
    assert indexer.wk_gate_ape.dtype == torch.bfloat16
    for parameter in (indexer.k_norm.weight, indexer.k_norm.bias, indexer.wk_gate_ape):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.count_nonzero()


def test_packed_images_match_independent_samples():
    model = TurboLing33FlashForConditionalGeneration(make_variant_vlm_config(hybrid=True)).eval()
    first = torch.tensor([[2, 62, 60, 63, 3]])
    second = torch.tensor([[4, 62, 60, 60, 63, 5]])
    pixels = torch.randn(12, 24)
    grids = torch.tensor([[1, 2, 2], [1, 2, 4]])
    with torch.no_grad():
        expected = torch.cat(
            [
                model(input_ids=first, pixel_values=pixels[:4], image_grid_thw=grids[:1]).logits,
                model(input_ids=second, pixel_values=pixels[4:], image_grid_thw=grids[1:]).logits,
            ],
            dim=1,
        )
    packed = model(
        input_ids=torch.cat([first, second], dim=1),
        pixel_values=pixels,
        image_grid_thw=grids,
        cu_seq_lens_q=torch.tensor([0, 5, 11], dtype=torch.int32),
    ).logits
    torch.testing.assert_close(packed, expected, atol=2e-6, rtol=2e-5)
    packed.square().mean().backward()
    for weight in (model.linear_proj[0].weight, model.model.visual.patch_embed.proj.weight):
        assert torch.isfinite(weight.grad).all() and weight.grad.norm() > 0


def test_hf_checkpoint_round_trip(tmp_path):
    from transformers import AutoModelForCausalLM

    config = make_variant_vlm_config(hybrid=True, index_weighted_pooling=True)
    model = TurboLing33FlashForConditionalGeneration(config).float()
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(
        tmp_path, attn_implementation="eager", dtype=torch.float32
    )
    assert isinstance(restored, TurboLing33FlashForConditionalGeneration)
    torch.testing.assert_close(restored.state_dict(), model.state_dict())


@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_hf_bf16_keeps_router_and_kda_in_fp32(tmp_path, norm):
    from transformers import AutoModelForCausalLM

    config = make_variant_vlm_config(hybrid=True, index_weighted_pooling=True, index_k_norm_type=norm)
    model = TurboLing33FlashForConditionalGeneration(config)
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(
        tmp_path, attn_implementation="eager", dtype=torch.bfloat16
    )
    kda, mla = restored.model.layers
    assert kda.attention.A_log.dtype == kda.attention.dt_bias.dtype == torch.float32
    assert mla.mlp.gate.weight.dtype == mla.mlp.gate.expert_bias.dtype == torch.float32
    assert {p.dtype for p in mla.attention.indexer.parameters()} == {torch.bfloat16}


def test_muon_recipe_keeps_query_layout_and_skips_native_kv():
    model = TurboLing33FlashForConditionalGeneration(make_variant_vlm_config(hybrid=True))
    recipe = model.get_optimizer_recipe("muon")
    prefix = "model.layers.1.attention"
    assert prefix not in recipe.qk_clip_specs
    assert f"{prefix}.q_b_proj.weight" in recipe.parameter_overrides
    for suffix in ("w_kc", "w_vc"):
        assert f"{prefix}.{suffix}" not in recipe.parameter_overrides


@pytest.mark.parametrize("sp_size", [1, 2])
def test_parallel_lifecycle_installs_csa_for_every_mla(monkeypatch, sp_size):
    config = make_variant_vlm_config(hybrid=True)
    model = TurboLing33FlashForConditionalGeneration(config)
    spec = model.get_sequence_parallel_input_slicing_spec()
    assert spec.module is model.model
    assert spec.forward_name == "_forward_text"
    assert spec.original_forward is model.model._forward_text.__func__
    calls = []
    monkeypatch.setattr(ling_model, "patch_rms_norm", lambda cls: calls.append(cls))
    monkeypatch.setattr(ling_model, "patch_kda_forward", lambda *args: calls.append(args))
    context = {"sp": {"sp_group": None, "sp_size": sp_size, "sp_rank": 0}}
    model.on_parallelized(context)
    assert calls == [
        standard.BailingMoeV3RMSNorm,
        (standard.BailingMoeV3KimiDeltaAttention, None, sp_size, 0),
    ]
    attentions = [
        layer.attention
        for layer in model.model.layers
        if isinstance(layer.attention, Ling33FlashMultiLatentAttention)
    ]
    assert attentions
    for attention in attentions:
        assert attention.forward.__self__ is attention
        assert attention.forward.__func__.func is csa.csa_forward
        assert attention.forward.__func__.keywords == context["sp"]


@pytest.mark.parametrize("dispatched", [False, True])
def test_csa_attention_explicitly_rejects_cache_decode(dispatched):
    config = make_variant_vlm_config()
    attention = Ling33FlashMultiLatentAttention(config.text_config, layer_idx=0)
    hidden = torch.randn(1, 1, config.text_config.hidden_size)
    rotary = (
        torch.ones(1, 1, config.text_config.qk_rope_head_dim),
        torch.zeros(1, 1, config.text_config.qk_rope_head_dim),
    )
    with pytest.raises(NotImplementedError, match="KV-cache"):
        if dispatched:
            csa.csa_forward(attention, hidden, rotary, None, past_key_values=object())
        else:
            attention(hidden, rotary, None, past_key_values=object())


def test_packed_update_and_resume(tmp_path):
    torch.manual_seed(5)
    config = make_variant_vlm_config(hybrid=True)
    model = TurboLing33FlashForConditionalGeneration(config).float().train()
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)

    def update(module, optimizer):
        optimizer.zero_grad(set_to_none=True)
        logits = module(input_ids=INPUT_IDS.clone(), cu_seq_lens_q=CU_SEQ_LENS).logits
        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), INPUT_IDS[:, 1:].flatten())
        loss.backward()
        optimizer.step()
        return loss.detach()

    layer = model.model.layers[-1].attention
    before = layer.dense.weight.detach().clone()
    frozen = layer.indexer.wk.weight.detach().clone()
    update(model, optim)
    assert not torch.equal(before, layer.dense.weight)
    assert torch.equal(frozen, layer.indexer.wk.weight)
    path = tmp_path / "state.pt"
    torch.save((model.state_dict(), optim.state_dict()), path)
    loss = update(model, optim)
    other = TurboLing33FlashForConditionalGeneration(config).float().train()
    resumed = torch.optim.AdamW(other.parameters())
    state, optimizer_state = torch.load(path, weights_only=True)
    other.load_state_dict(state)
    resumed.load_state_dict(optimizer_state)
    torch.testing.assert_close(update(other, resumed), loss)
    torch.testing.assert_close(model.state_dict(), other.state_dict())
