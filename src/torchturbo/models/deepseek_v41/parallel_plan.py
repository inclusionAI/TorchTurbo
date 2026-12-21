"""Native DeepSeek V4.1 FSDP2 plan."""

import torch
import torch.nn.functional as F
from torch.distributed.tensor import Shard

from ...parallel import FSDPParallelPlan, FSDPPlacementSpec, FSDPPlanSpec
from ..modules.moe.config_converter import get_base_moe_config
from ..modules.moe.moe_layer import MoEConfig, MoELayer, MoESubmodules
from ..modules.moe.module import ModuleSpec
from .configuration_deepseek_v41 import DeepseekV41Config
from .modeling_deepseek_v41 import (
    DeepseekV41GroupedMLP,
    DeepseekV41MoE,
    DeepseekV41Router,
)


class DeepseekV41MoELayerWrapper(MoELayer):
    """Exclude trailing SP padding from routing and restore the local sequence."""

    def forward(self, hidden_states: torch.Tensor, valid_tokens: int | None = None) -> torch.Tensor:
        tail = 0
        if valid_tokens is not None:
            tail = hidden_states.size(1) - valid_tokens
            hidden_states = hidden_states[:, :valid_tokens]
        output, _ = super().forward(hidden_states)
        return F.pad(output, (0, 0, 0, tail)) if tail else output


def replace_moe(
    original_module: DeepseekV41MoE,
    hf_config: DeepseekV41Config,
    ep_info: dict,
    **kwargs,
) -> DeepseekV41MoELayerWrapper:
    text = hf_config.text_config
    config = MoEConfig(**get_base_moe_config(
        text, ep_info["ep_size"],
        num_moe_experts=text.n_routed_experts,
        moe_router_dtype="fp32",
        moe_router_topk_scaling_factor=text.routed_scaling_factor,
        moe_router_score_function=text.scoring_func,
        moe_router_pre_softmax=True,
        moe_router_enable_expert_bias=True,
        moe_swiglu_limit=[text.swiglu_limit] * text.num_hidden_layers,
        params_dtype=torch.float32,
    ))
    moe = DeepseekV41MoELayerWrapper(
        config=config,
        ep_group=ep_info["ep_group"],
        submodules=MoESubmodules(experts=ModuleSpec(module=DeepseekV41GroupedMLP)),
        layer_number=original_module.layer_idx,
    )
    moe.router = DeepseekV41Router(config, original_module)
    if original_module.gate.bias_vl is not None:
        moe.router.register_buffer("expert_bias_vl", original_module.gate.bias_vl.detach())
    moe.shared_experts = original_module.shared_experts
    return moe


def get_parallel_plan() -> FSDPParallelPlan:
    fp32_parameters = (
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
        "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
        "attn_sink",
    )
    return FSDPParallelPlan(
        plan={
            # A decoder owns its native expert modules and CSA2 projections.
            "layers.*": FSDPPlanSpec(
                standalone_world_shard=True,
                activation_checkpoint=True,
                cast_forward_inputs=False,
            ),
            "layers.*.ffn": FSDPPlanSpec(replace_module=replace_moe),
            "layers.*.ffn.experts": FSDPPlanSpec(
                placement=FSDPPlacementSpec(Shard(0), "edp"),
            ),
            # Keep the final norm on the default policy and shard the FP32 head separately.
            "norm": FSDPPlanSpec(standalone_world_shard=True),
            "head": FSDPPlanSpec(
                standalone_world_shard=True, cast_forward_inputs=False, keep_fp32_params=True,
            ),
            # Engram runs before the decoder boundary so it needs its own unit.
            "layers.*.engram": FSDPPlanSpec(standalone_world_shard=True, activation_checkpoint=True),
            **{f"**.{name}": FSDPPlanSpec(no_shard=True) for name in fp32_parameters},
        },
        sp_size=1,
        ep_size=1,
    )
