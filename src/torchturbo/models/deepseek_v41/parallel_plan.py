"""Native DeepSeek V4.1 FSDP2 plan."""

from torch.distributed.tensor import Shard

from ...parallel import FSDPParallelPlan, FSDPPlacementSpec, FSDPPlanSpec
from .engram.host_embedding import replace_host_embedding
from .modeling_deepseek_v41 import replace_moe


def get_parallel_plan(*, engram_host_offload: bool = False) -> FSDPParallelPlan:
    fp32_parameters = (
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
        "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
        "attn_sink",
    )
    host_table = {}
    if engram_host_offload:
        host_table["layers.*.engram.embed"] = FSDPPlanSpec(no_shard=True, replace_module=replace_host_embedding)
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
            **host_table,
            **{f"**.{name}": FSDPPlanSpec(no_shard=True) for name in fp32_parameters},
        },
        sp_size=1,
        ep_size=1,
    )
