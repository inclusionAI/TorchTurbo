"""End-to-end SP slicing tests for Qwen3.5-MoE-Text with MTP."""

import pytest
import torch
from torch import nn

from torchturbo.models.modules.attention.ulysses import (
    patch_forward_for_sp_input_slicing,
)
from torchturbo.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeGatedDeltaNet,
    Qwen3_5MoeMultiTokenPredictor,
    Qwen3_5MoeTextModel,
)
from torchturbo.models.qwen3_5_moe_text.configuration_qwen3_5_moe_text import (
    Qwen3_5MoeTextConfig,
)
from torchturbo.models.qwen3_5_moe_text.model import (
    TurboQwen3_5MoeTextForCausalLM,
)


@pytest.mark.parametrize("rank", [0, 1])
def test_qwen3_5_moe_text_sp_dual_boundaries_shift_and_slice(monkeypatch, rank):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        Qwen3_5MoeGatedDeltaNet, "forward", Qwen3_5MoeGatedDeltaNet.forward
    )

    config = Qwen3_5MoeTextConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        layer_types=["full_attention"],
        mtp_num_hidden_layers=2,
        pad_token_id=9,
        use_cache=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [1, 1, 0],
        },
    )
    config._attn_implementation = "eager"
    model = TurboQwen3_5MoeTextForCausalLM(config).train()
    monkeypatch.setattr(model, "register_sp_attention_interface", lambda *args: None)

    sp = {"sp_group": object(), "sp_size": 2, "sp_rank": rank}
    patch_forward_for_sp_input_slicing(
        model.get_sequence_parallel_input_slicing_spec(), **sp
    )
    model.on_parallelized({"sp": sp})

    assert model.model.forward.__wrapped__ is Qwen3_5MoeTextModel.forward
    assert model.mtp.forward.__wrapped__ is Qwen3_5MoeMultiTokenPredictor.forward

    # First sample (length 5) crosses the SP=2 boundary between token 3 and 4.
    cu = torch.tensor([0, 5, 6], dtype=torch.int32)
    global_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 0, 1]])
    shard = slice(rank * 4, (rank + 1) * 4)

    class CaptureLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, hidden_states, **kwargs):
            self.calls.append((hidden_states.shape, kwargs))
            return hidden_states

    backbone_layer = CaptureLayer()
    mtp_layers = nn.ModuleList([CaptureLayer(), CaptureLayer()])
    model.model.layers = nn.ModuleList([backbone_layer])
    model.mtp.layers = mtp_layers

    seen_ids = []
    model.model.embed_tokens.register_forward_pre_hook(
        lambda module, args: seen_ids.append(args[0].clone())
    )

    outputs = model(
        input_ids=global_ids,
        position_ids=positions,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=5,
        max_length_k=5,
    )

    assert outputs.logits.shape == (1, 4, 17)
    assert len(outputs.mtp_logits) == 2
    expected_ids = (
        [[[1, 2, 3, 4]], [[2, 3, 4, 5]], [[3, 4, 5, 9]]]
        if rank == 0
        else [[[5, 6, 0, 0]], [[9, 9, 9, 9]], [[9, 9, 9, 9]]]
    )
    assert [ids.tolist() for ids in seen_ids] == expected_ids

    for layer in (backbone_layer, *mtp_layers):
        assert len(layer.calls) == 1
        shape, kwargs = layer.calls[0]
        assert shape == (1, 4, 8)
        torch.testing.assert_close(kwargs["position_ids"], positions[:, shard])
        assert kwargs["position_embeddings"][0].shape[1] == 4
        assert kwargs["cu_seq_lens_q"] is cu
        assert kwargs["cu_seq_lens_k"] is cu
        assert kwargs["max_length_q"] == kwargs["max_length_k"] == 5
