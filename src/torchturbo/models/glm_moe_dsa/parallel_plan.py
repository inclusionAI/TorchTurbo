from typing import Any

import torch.nn.functional as F

from ...parallel import FSDPPlanSpec, FSDPParallelPlan
from ..modules.moe.moe_layer import MoELayer, MoEConfig
from ..modules.moe.config_converter import get_base_moe_config


def _is_moe_module(module: Any) -> bool:
    return hasattr(module, "experts") and hasattr(module, "gate")


def _replace_moe_only(
    original_module, hf_config, sp_info, ep_info,
    engine_config, **kwargs
):
    if not _is_moe_module(original_module):
        return original_module

    ep_group = ep_info["ep_group"]

    glm5_config_kwargs = get_base_moe_config(
        runtime_moe_config=engine_config.moe,
        hidden_size=hf_config.hidden_size,
        gated_linear_unit=True,
        activation_func=F.silu,
        moe_ffn_hidden_size=hf_config.moe_intermediate_size,
        num_moe_experts=hf_config.n_routed_experts,
        moe_router_topk=hf_config.num_experts_per_tok,
        moe_router_num_groups=hf_config.n_group,
        moe_router_group_topk=hf_config.topk_group,
        moe_router_topk_scaling_factor=hf_config.routed_scaling_factor,
        moe_router_score_function="sigmoid",
        moe_router_dtype="fp32",
        moe_router_enable_expert_bias=True,
    )
    moe_config = MoEConfig(**glm5_config_kwargs)

    moe_layer = MoELayer(
        config=moe_config,
        ep_group=ep_group,
        sp_group=sp_info["sp_group"],
    )

    if hasattr(original_module, "shared_experts"):
        moe_layer.shared_experts = original_module.shared_experts

    return moe_layer


def get_parallel_plan() -> FSDPParallelPlan:
    from torch.distributed._tensor import Shard
    from ...parallel import FSDPPlacementSpec

    return FSDPParallelPlan(
        plan={
            "model.layers.*": FSDPPlanSpec(
                activation_checkpoint=True,
            ),
            "model.layers.*.mlp.experts": FSDPPlanSpec(
                placement=FSDPPlacementSpec(Shard(0), "edp"),
            ),
            "model.layers.*.mlp": FSDPPlanSpec(replace_module=_replace_moe_only),
            "model.embed_tokens": FSDPPlanSpec(
                standalone_world_shard=True,
            ),
            "lm_head": FSDPPlanSpec(
                standalone_world_shard=True,
            ),
        },
        sp_size=1,
        ep_size=1,
    )
