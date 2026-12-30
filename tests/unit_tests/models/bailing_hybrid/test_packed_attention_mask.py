import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import torchturbo.ops as turbo_ops
from torchturbo.models.bailing_hybrid import modeling_bailing_moe_v3 as modeling
from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM


class _CapturedKDA(Exception):
    pass


@pytest.mark.parametrize(
    ("cu_seq_lens", "num_tokens"),
    [
        ([0, 2, 4], 4),
        ([0, 2, 4], 5),  # one padding token beyond the last boundary
    ],
)
def test_model_preserves_packed_boundaries_for_kda(monkeypatch, cu_seq_lens, num_tokens):
    captured = []

    def capture_conv(**kwargs):
        packed = kwargs["packed_params"]
        assert packed.cu_seqlens_list[-1] == kwargs["x"].size(1)
        captured.append(packed.cu_seqlens_list)
        return kwargs["x"], None

    def capture_kda(**kwargs):
        captured.append(kwargs["cu_seqlens"].tolist())
        raise _CapturedKDA

    monkeypatch.setattr(
        turbo_ops, "ops", SimpleNamespace(causal_conv1d=capture_conv, kda=capture_kda)
    )
    monkeypatch.setitem(
        sys.modules, "fla.modules.fused_norm_gate", SimpleNamespace(rms_norm_gated=None)
    )
    attention_type = modeling.BailingMoeV3KimiDeltaAttention
    monkeypatch.setattr(attention_type, "forward", attention_type.forward)
    TurboBailingMoeV3ForCausalLM.patch_kda_forward(None, 1, 0)

    def identity(x):
        return x

    conv = SimpleNamespace(weight=torch.ones(2, 1, 2), bias=None, activation="silu")
    attention = SimpleNamespace(
        mode="chunk",
        q_proj=identity,
        k_proj=identity,
        v_proj=identity,
        q_conv1d=conv,
        k_conv1d=conv,
        v_conv1d=conv,
        no_kda_lora=True,
        f_proj=identity,
        b_proj=lambda x: x[..., :1],
        head_k_dim=2,
        head_dim=2,
        A_log=torch.zeros(1),
        dt_bias=torch.zeros(2),
        safe_gate=True,
        lower_bound=-5,
    )
    decoder = SimpleNamespace(
        input_layernorm=identity,
        attention_layer_type="linear_attention",
        attention=lambda **kwargs: attention_type.forward(attention, **kwargs),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(
            output_attentions=False,
            output_hidden_states=False,
            output_router_logits=False,
            use_cache=False,
            use_return_dict=False,
            layer_group_size=2,
        ),
        gradient_checkpointing=False,
        training=True,
        _use_flash_attention_2=True,
        _use_sdpa=False,
        num_nextn_predict_layers=0,
        rotary_emb=lambda hidden, positions: None,
        layers=[
            lambda *args, **kwargs: modeling.BailingMoeV3DecoderLayer.forward(
                decoder, *args, **kwargs
            )
        ],
    )
    positions = [0, 1, 0, 1] + [0] * (num_tokens - 4)

    with pytest.raises(_CapturedKDA):
        modeling.BailingMoeV3Model.forward(
            model,
            inputs_embeds=torch.ones(1, num_tokens, 2),
            attention_mask=None,
            position_ids=torch.tensor([positions]),
            cu_seq_lens_q=torch.tensor(cu_seq_lens, dtype=torch.int32),
        )

    # Conv and KDA require complete coverage; padding is an isolated segment.
    expected = cu_seq_lens + ([num_tokens] if num_tokens > cu_seq_lens[-1] else [])
    assert captured == [expected] * 4


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_backbone_and_mtp_attention_keep_prefix_metadata(use_checkpoint):
    captured = []

    def attention(hidden_states, **kwargs):
        captured.append(kwargs)
        return hidden_states.sin(), None, None

    class Layer(torch.nn.Module):
        def __init__(self, mtp=False):
            super().__init__()
            self.mtp = mtp
            self.attention_layer_type = "attention"
            self.attention = attention
            self.input_layernorm = torch.nn.Identity()
            self.post_attention_layernorm = torch.nn.Identity()
            self.mlp = torch.nn.Identity()
            self.enorm = torch.nn.Identity()
            self.hnorm = torch.nn.Identity()
            self.eh_proj = torch.nn.Linear(4, 2)
            self.final_layernorm = torch.nn.Identity()

        def forward(self, *args, **kwargs):
            layer_cls = modeling.BailingMoeV3MTPLayer if self.mtp else modeling.BailingMoeV3DecoderLayer
            return layer_cls.forward(self, *args, **kwargs)

    model = SimpleNamespace(
        config=SimpleNamespace(
            output_attentions=False,
            output_hidden_states=False,
            output_router_logits=False,
            use_cache=False,
            use_return_dict=True,
            layer_group_size=2,
        ),
        gradient_checkpointing=use_checkpoint,
        _gradient_checkpointing_func=partial(checkpoint, use_reentrant=True),
        training=True,
        _use_flash_attention_2=True,
        _use_sdpa=False,
        num_nextn_predict_layers=1,
        _mtp_detach_heads=False,
        rotary_emb=lambda hidden, positions: None,
        norm=torch.nn.Identity(),
        word_embeddings=torch.nn.Embedding(16, 2),
        layers=[Layer(), Layer(mtp=True)],
    )
    from torchturbo.models.modules.mtp import prepare_mtp_inputs

    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 0]])
    mtp_shifted_input_ids, _ = prepare_mtp_inputs(
        input_ids, num_layers=1, pad_token_id=0, cu_seq_lens_q=cu
    )
    output = modeling.BailingMoeV3Model.forward(
        model,
        input_ids=input_ids,
        position_ids=torch.tensor([[0, 1, 0, 1, 2, 0]]),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=3,
        max_length_k=3,
        mtp_shifted_input_ids=mtp_shifted_input_ids,
    )
    (output.last_hidden_state.sum() + output.mtp_hidden_states[0].sum()).backward()

    assert len(captured) == (4 if use_checkpoint else 2)
    for kwargs in captured:
        torch.testing.assert_close(kwargs["cu_seq_lens_q"], cu)
        torch.testing.assert_close(kwargs["cu_seq_lens_k"], cu)
        assert kwargs["max_length_q"] == kwargs["max_length_k"] == 3
    assert cu.tolist() == [0, 2, 5]


@pytest.mark.parametrize("rank", [0, 1])
def test_sp_shifts_global_ids_before_model_slicing(monkeypatch, rank):
    import importlib

    from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import (
        BailingMoeV3Config,
    )
    from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM
    from torchturbo.models.modules.attention.ulysses import (
        patch_forward_for_sp_input_slicing,
    )
    from torchturbo.ops import get_or_create_ops
    from torchturbo.runtime.cpu import CpuRuntime

    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=CpuRuntime())
    monkeypatch.setattr(
        modeling.BailingMoeV3RMSNorm, "forward", modeling.BailingMoeV3RMSNorm.forward
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    config = BailingMoeV3Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_nextn_predict_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        kv_lora_rank=4,
        num_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        moe_intermediate_size=8,
        first_k_dense_replace=1,
        layer_group_size=1,
        pad_token_id=9,
        max_position_embeddings=32,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    model = TurboBailingMoeV3ForCausalLM(config).train()
    model.config._attn_implementation = "flash_attention_2"
    monkeypatch.setattr(model, "register_sp_attention_interface", lambda *args: None)
    monkeypatch.setattr(model, "patch_kda_forward", lambda *args: None)

    seen_positions = []
    seen_cu = []

    class FakeAttention(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            seen_positions.append(kwargs["position_ids"].clone())
            seen_cu.append(kwargs["cu_seq_lens_q"])
            return hidden_states, None, None

    for layer in model.model.layers:
        layer.attention = FakeAttention()

    sp = {"sp_group": object(), "sp_size": 2, "sp_rank": rank}
    patch_forward_for_sp_input_slicing(
        model.get_sequence_parallel_input_slicing_spec(), **sp
    )
    model.on_parallelized({"sp": sp})
    assert model.model.forward.__wrapped__ is modeling.BailingMoeV3Model.forward

    seen_ids = []
    model.model.word_embeddings.register_forward_pre_hook(
        lambda module, args: seen_ids.append(args[0].clone())
    )

    # First sample (length 5) crosses the SP=2 boundary between token 3 and 4;
    # second sample has length 1, followed by 2 SP tail padding tokens.
    cu = torch.tensor([0, 5, 6], dtype=torch.int32)
    global_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 0, 1]])
    shard = slice(rank * 4, (rank + 1) * 4)

    outputs = model(
        input_ids=global_ids,
        position_ids=positions,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=5,
        max_length_k=5,
    )

    assert outputs.logits.shape == (1, 4, 16)
    assert len(outputs.mtp_logits) == 2
    expected_ids = (
        [[[1, 2, 3, 4]], [[2, 3, 4, 5]], [[3, 4, 5, 9]]]
        if rank == 0
        else [[[5, 6, 0, 0]], [[9, 9, 9, 9]], [[9, 9, 9, 9]]]
    )
    assert [ids.tolist() for ids in seen_ids] == expected_ids
    assert len(seen_positions) == 3
    for pos, layer_cu in zip(seen_positions, seen_cu, strict=True):
        torch.testing.assert_close(pos, positions[:, shard])
        assert layer_cu is cu


def test_bailing_model_direct_call_prepares_mtp_inputs_fallback(monkeypatch):
    from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import (
        BailingMoeV3Config,
    )

    config = BailingMoeV3Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_nextn_predict_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        kv_lora_rank=4,
        num_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        moe_intermediate_size=8,
        first_k_dense_replace=1,
        layer_group_size=1,
        pad_token_id=9,
        max_position_embeddings=32,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    backbone = modeling.BailingMoeV3Model(config).train()
    seen_ids = []
    backbone.word_embeddings.register_forward_pre_hook(
        lambda module, args: seen_ids.append(args[0].clone())
    )

    outputs = backbone(input_ids=torch.tensor([[1, 2, 3, 4]]))
    assert len(outputs.mtp_hidden_states) == 1
    assert [ids.tolist() for ids in seen_ids] == [[[1, 2, 3, 4]], [[2, 3, 4, 9]]]

