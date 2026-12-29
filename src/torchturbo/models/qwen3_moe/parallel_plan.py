import torch.nn.functional as F
from ...parallel import FSDPPlanSpec, FSDPParallelPlan
from ..modules.moe.moe_layer import MoELayer, MoEConfig
from ..modules.moe.config_converter import get_base_moe_config


class QWen3MoeLayerWrapper(MoELayer):

    def __init__(
        self, original_module, hf_config, sp_info, ep_info,
        engine_config, **kwargs
    ):
        ep_group = ep_info["ep_group"]
        qwen3_config_kwargs = get_base_moe_config(
            runtime_moe_config=engine_config.moe,
            hidden_size=hf_config.hidden_size,
            gated_linear_unit=True,
            activation_func=F.silu,
            moe_ffn_hidden_size=hf_config.moe_intermediate_size,
            num_moe_experts=hf_config.num_experts,
            moe_router_topk=hf_config.num_experts_per_tok,
            params_dtype=hf_config.torch_dtype,
            moe_router_pre_softmax=not hf_config.norm_topk_prob,
        )
        moe_config = MoEConfig(**qwen3_config_kwargs)

        super().__init__(
            config=moe_config,
            ep_group=ep_group,
            sp_group=sp_info["sp_group"],
        )

        if hasattr(original_module, "shared_experts"):
            self.shared_experts = original_module.shared_experts

    def forward(self, hidden_states, input_ids=None):
        output, _ = super().forward(hidden_states, input_ids)
        return output


def get_parallel_plan() -> FSDPParallelPlan:
    from torch.distributed._tensor import Shard
    from ...parallel import FSDPPlacementSpec

    return FSDPParallelPlan(
        plan={
            "model.layers.*.mlp.experts": FSDPPlanSpec(
                placement=FSDPPlacementSpec(Shard(0), "edp"),
            ),
            "model.layers.*.mlp": FSDPPlanSpec(replace_module=QWen3MoeLayerWrapper),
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
