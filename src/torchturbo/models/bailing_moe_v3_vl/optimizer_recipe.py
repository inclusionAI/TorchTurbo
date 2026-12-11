"""Bailing V3 VL parameter semantics for TorchTurbo's distributed Muon."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import Shard

from torchturbo.engine.optimizers import (
    AttentionPerHeadComputeView,
    ExcludeFromMuon,
    MLAQKClipSpec,
    MuonParameterOverride,
    MuonParameterSpec,
    MuonRecipe,
    Owned,
)

from .modeling_bailing_moe_v3_vl import BailingMoeV3MultiLatentAttention


def get_muon_recipe(model: nn.Module) -> MuonRecipe:
    """Describe text attention layouts and vision matrices for Muon.

    MLA and KDA final projections contain one contiguous matrix per head;
    scalar gates use AdamW. Low-rank input projections keep the default whole
    matrix layout, and fused experts declare their own layouts in GroupedMLP.
    MTP layers share the text decoder's namespace and use MLA semantics.
    """
    text_config = model.config.text_config
    per_head = MuonParameterSpec(
        compute_placement=Shard(0),
        compute_view=AttentionPerHeadComputeView(text_config.num_attention_heads),
    )
    query_projection = "q_proj" if text_config.q_lora_rank is None else "q_b_proj"
    kda_gate_suffix = "proj" if text_config.no_kda_lora else "b_proj"
    parameter_overrides: dict[str, MuonParameterOverride] = {
        "model.visual.pos_embed.weight": MuonParameterSpec(compute_placement=Owned()),
    }
    qk_clip_specs: dict[str, MLAQKClipSpec] = {}
    for layer_index, layer in enumerate(model.model.layers):
        attention_fqn = f"model.layers.{layer_index}.attention"
        if isinstance(layer.attention, BailingMoeV3MultiLatentAttention):
            projections = [query_projection, "kv_b_proj"]
            gate_type = text_config.gated_attention_proj_granularity_type
            if gate_type == "head_wise":
                parameter_overrides[f"{attention_fqn}.g_proj.weight"] = ExcludeFromMuon()
            elif gate_type == "element_wise":
                projections.append("g_proj")
            # KDA has no per-head QK logits to observe, so only MLA is clipped.
            qk_clip_specs[attention_fqn] = MLAQKClipSpec(
                query_projection=query_projection,
                key_value_projection="kv_b_proj",
                num_heads=text_config.num_attention_heads,
                qk_nope_head_dim=text_config.qk_nope_head_dim,
                qk_rope_head_dim=text_config.qk_rope_head_dim,
                v_head_dim=text_config.v_head_dim,
            )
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
    return MuonRecipe(
        parameter_overrides=parameter_overrides,
        qk_clip_specs=qk_clip_specs,
        decay_norm_weights=True,
    )


def register_expert_bias_update(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Register a pre-step hook that updates router bias to balance expert loads.

    After gradient accumulation, use global-batch token counts to favor
    underused experts and discourage overused experts, then center each
    router's bias at zero.

    FSDP2 has every router on every rank. Router counts are collected before
    expert dispatch over disjoint SP-local tokens; WORLD spans DP x SP, so
    one sum covers the global batch without an additional EP reduction.
    """
    from ..modules.moe.router import TopKRouter

    routers = tuple(
        module for module in model.modules()
        if isinstance(module, TopKRouter) and module.enable_expert_bias
    )
    if not routers:
        return

    @torch.no_grad()
    def before_step(optimizer, args, kwargs):
        counts = []
        for router in routers:
            router._maintain_float32_expert_bias()
            local_counts = router._buffers.get("local_tokens_per_expert")
            # An unused router contributes zero while keeping all ranks in the
            # same collective, including ranks with no tokens for that layer.
            counts.append(
                torch.zeros_like(router.expert_bias)
                if local_counts is None else local_counts.float()
            )
        global_counts = torch.stack(counts)
        if dist.is_initialized():
            dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
        offsets = global_counts.mean(dim=-1, keepdim=True) - global_counts
        for router, offset in zip(routers, offsets, strict=True):
            router.expert_bias.add_(offset.sign(), alpha=1e-4)
            router.expert_bias.sub_(router.expert_bias.mean())
            local_counts = router._buffers.get("local_tokens_per_expert")
            if local_counts is not None:
                local_counts.zero_()

    optimizer.register_step_pre_hook(before_step)
