"""Ling 3.3 Flash parameter semantics for TorchTurbo's distributed Muon."""

from __future__ import annotations

from torch import nn
from torch.distributed.tensor import Shard

from torchturbo.engine.optimizers import (
    AttentionPerHeadComputeView,
    ExcludeFromMuon,
    MuonParameterOverride,
    MuonParameterSpec,
    MuonRecipe,
)

from .modeling_bailing_moe_v3_3 import BailingMoeV3MultiLatentAttention


def get_muon_recipe(model: nn.Module) -> MuonRecipe:
    """Describe text attention layouts while keeping vision parameters on AdamW.

    MLA and KDA final projections contain one contiguous matrix per head;
    scalar gates use AdamW. Low-rank input projections keep the default whole
    matrix layout, and fused experts declare their own layouts in GroupedMLP.
    The native 3D w_kc and w_vc parameters stay on AdamW.
    """
    text_config = model.config.text_config
    per_head = MuonParameterSpec(
        compute_placement=Shard(0),
        compute_view=AttentionPerHeadComputeView(text_config.num_attention_heads),
    )
    query_projection = "q_proj" if text_config.q_lora_rank is None else "q_b_proj"
    kda_gate_suffix = "proj" if text_config.no_kda_lora else "b_proj"
    parameter_overrides: dict[str, MuonParameterOverride] = {
        "model.visual.**": ExcludeFromMuon(),
        "linear_proj.**": ExcludeFromMuon(),
    }
    for layer_index, layer in enumerate(model.model.layers):
        attention_fqn = f"model.layers.{layer_index}.attention"
        if isinstance(layer.attention, BailingMoeV3MultiLatentAttention):
            projections = [query_projection]
            gate_type = text_config.gated_attention_proj_granularity_type
            if gate_type == "head_wise":
                parameter_overrides[f"{attention_fqn}.g_proj.weight"] = ExcludeFromMuon()
            elif gate_type == "element_wise":
                projections.append("g_proj")
        else:
            projections = [
                "q_proj",
                "k_proj",
                "v_proj",
                f"f_{kda_gate_suffix}",
                f"g_{kda_gate_suffix}",
            ]
            parameter_overrides[f"{attention_fqn}.b_proj.weight"] = ExcludeFromMuon()
        for projection in projections:
            parameter_overrides[f"{attention_fqn}.{projection}.weight"] = per_head
    return MuonRecipe(parameter_overrides=parameter_overrides)
