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
