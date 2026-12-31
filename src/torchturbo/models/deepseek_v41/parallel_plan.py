"""Native DeepSeek V4.1 FSDP2 plan."""

import torch
from torch.distributed.tensor import Shard

from ...parallel import FSDPParallelPlan, FSDPPlacementSpec, FSDPPlanSpec
from ..modules.moe.config_converter import get_base_moe_config
from ..modules.moe.moe_layer import MoEConfig, MoELayer
from .configuration_deepseek_v41 import DeepseekV41Config
from .modeling_deepseek_v41 import DeepseekV41MoE


def replace_moe(
    original_module: DeepseekV41MoE,
    hf_config: DeepseekV41Config,
    sp_info: dict,
    ep_info: dict,
    **kwargs,
) -> MoELayer:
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
    moe = MoELayer(
        config=config,
        ep_group=ep_info["ep_group"],
        sp_group=sp_info["sp_group"],
        layer_number=original_module.layer_idx,
    )

    if original_module.gate.bias_vl is not None:
        moe.router.register_buffer("expert_bias_vl", original_module.gate.bias_vl.detach())
    moe.shared_experts = original_module.shared_experts
    grouped_activation = moe.experts.activation_func

    def activate(gate: torch.Tensor, up: torch.Tensor | None = None) -> torch.Tensor:
        # GroupedMLP passes one packed projection; shared experts pass gate and up separately.
        projections = gate if up is None else torch.cat((gate, up), dim=-1)
        # An EP rank can receive no tokens. Keep the autograd edge without launching Triton.
        if projections.numel() == 0:
            return projections.chunk(2, dim=-1)[0]
        return grouped_activation(projections)

    moe.experts.activation_func = activate
    moe.shared_experts._activate = activate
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
            # Engram runs before the decoder boundary so it needs its own unit.
            "layers.*.engram": FSDPPlanSpec(standalone_world_shard=True, activation_checkpoint=True),
            # Keep frozen vision weights out of the root all-gather during text SFT.
            "vision": FSDPPlanSpec(standalone_world_shard=True),
            "aligner": FSDPPlanSpec(standalone_world_shard=True),
            **{f"**.{name}": FSDPPlanSpec(no_shard=True) for name in fp32_parameters},
        },
        sp_size=1,
        ep_size=1,
    )
