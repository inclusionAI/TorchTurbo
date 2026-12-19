"""FSDP2/EP placement for the language and vision towers."""

from ...parallel import FSDPPlanSpec, FSDPParallelPlan, FSDPPlacementSpec
from ..modules.moe.config_converter import get_base_moe_config
from ..modules.moe.moe_layer import MoELayer, MoEConfig, MoESubmodules
from ..modules.moe.experts import GroupedMLP
from ..modules.moe.module import ModuleSpec
from .modeling_glm5_next import Glm5NextTextMoE


def _replace_moe_only(
    original_module, hf_config, sp_info, ep_info, moe_submodules,
    engine_config=None, **kwargs,
):
    if not isinstance(original_module, Glm5NextTextMoE):
        return original_module
    config = hf_config.text_config
    moe_config = MoEConfig(
        **get_base_moe_config(
            config,
            ep_info["ep_size"],
            num_moe_experts=config.n_routed_experts,
            moe_router_num_groups=config.n_group,
            moe_router_group_topk=config.topk_group,
            moe_router_topk_scaling_factor=config.routed_scaling_factor,
            moe_router_score_function=getattr(config, "scoring_func", "sigmoid"),
            moe_router_dtype="fp32",
            moe_router_enable_expert_bias=True,
            moe_aux_loss_coeff=(engine_config.moe.aux_loss_coeff if engine_config else 0.0),
            moe_z_loss_coeff=(engine_config.moe.z_loss_coeff if engine_config else 0.0),
            moe_swiglu_limit=[config.swiglu_limit] * config.num_hidden_layers,
        )
    )
    result = MoELayer(
        moe_config,
        ep_info["ep_group"],
        submodules=moe_submodules,
        layer_number=original_module.layer_idx,
        sp_group=sp_info["sp_group"],
    )
    result.shared_experts = original_module.shared_experts
    return result


def get_parallel_plan(sp_size=1, ep_size=1):
    from torch.distributed._tensor import Shard

    experts = MoESubmodules(experts=ModuleSpec(module=GroupedMLP))
    return FSDPParallelPlan(
        plan={
            "model.language_model.layers.*": FSDPPlanSpec(activation_checkpoint=True),
            "model.visual.blocks.*": FSDPPlanSpec(activation_checkpoint=True),
            "model.language_model.layers.*.mlp.experts": FSDPPlanSpec(
                placement=FSDPPlacementSpec(Shard(0), "edp")
            ),
            "model.language_model.layers.*.mlp": FSDPPlanSpec(
                replace_module=_replace_moe_only,
                module_kwargs={"moe_submodules": experts},
            ),
            "model.language_model.embed_tokens": FSDPPlanSpec(
                standalone_world_shard=True
            ),
            "model.visual": FSDPPlanSpec(standalone_world_shard=True),
            "lm_head": FSDPPlanSpec(standalone_world_shard=True),
            **{
                f"**.hc_{kind}_{part}": FSDPPlanSpec(no_shard=True)
                for kind in ("attn", "ffn")
                for part in ("fn", "base", "scale")
            },
        },
        sp_size=sp_size,
        ep_size=ep_size,
    )
