"""HyperMulticore expert-parallel SwiGLU on Ascend A3."""

from __future__ import annotations

from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary, WeakValueDictionary

import torch

from torchturbo.logging import get_logger
from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...moe import MegaMoEContext
from ...registry import register_op

if TYPE_CHECKING:
    from hyper_multicore import MegaMoeExperts

logger = get_logger(__name__)


@register_op(
    op_name="mega_moe",
    impl_name="hmc_mega_moe",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class HmcMegaMoe(OpImpl):
    def __init__(self) -> None:
        self._executors: WeakValueDictionary[tuple, _HmcExpertCall] = WeakValueDictionary()
        self._context_executors: WeakKeyDictionary[MegaMoEContext, _HmcExpertCall] = WeakKeyDictionary()

    def available(self) -> bool:
        try:
            from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters  # noqa: F401
        except (ImportError, OSError):
            return False
        return True

    def __call__(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, *,
        expert_weights: tuple[torch.Tensor, torch.Tensor], context: MegaMoEContext,
        expert_indices: torch.Tensor, training: bool = True,
    ) -> torch.Tensor:
        if expert_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("HMC MegaMoE requires integer expert IDs (int32 or int64).")
        run = self._context_executors.get(context)
        if run is None:
            run = self._context_executors[context] = self._get_expert_call(context, expert_weights)
        return run(hidden_states, expert_indices, probs, expert_weights, training)

    def _get_expert_call(
        self, context: MegaMoEContext, weights: tuple[torch.Tensor, torch.Tensor],
    ) -> _HmcExpertCall:
        ep_size = torch.distributed.get_world_size(context.ep_group) if context.ep_group is not None else 1
        if ep_size <= 1:
            raise ValueError("HMC MegaMoE requires expert parallelism with ep_size > 1.")
        expert_balance = context.expert_balance
        if expert_balance not in (None, "hot_replica"):
            raise ValueError("HMC MegaMoE expert_balance must be null or 'hot_replica'.")
        max_tokens_per_rank = context.max_tokens_per_rank if expert_balance == "hot_replica" else None
        limit = context.swiglu_limit or None
        key = (context.ep_group, weights[0].shape[1], weights[1].shape[1], context.num_experts,
               context.top_k, limit, bool(limit and context.clamp_after_silu), expert_balance,
               max_tokens_per_rank)
        # Routes and expert parameters are supplied for each invocation.
        run = self._executors.get(key)
        if run is None:
            run = self._executors[key] = _HmcExpertCall(key)
        return run


class _HmcExpertCall:
    """Keep one executor per compatible expert configuration."""

    def __init__(self, key: tuple) -> None:
        self._key = key
        self._executor: MegaMoeExperts | None = None

    def __call__(
        self, inputs: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor,
        weights: tuple[torch.Tensor, torch.Tensor], training: bool,
    ) -> torch.Tensor:
        executor = self._executor
        if executor is None:
            executor = self._executor = self._create_executor(*self._key)
        weights = tuple(weight.bfloat16() if weight.dtype == torch.float32 else weight for weight in weights)
        if executor.training != training:
            executor.train(training)
        return executor(inputs, ids.int(), probs, expert_weights=weights)

    @staticmethod
    def _create_executor(
        ep_group, hidden_size, intermediate_size, num_experts, top_k, limit, clamp_after_silu, expert_balance, max_tokens_per_rank,
    ) -> MegaMoeExperts:
        from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, SwiGLUParameters

        options = {}
        if expert_balance == "hot_replica":
            from hyper_multicore import MegaMoePlacementOptions
            from hyper_multicore.modules.hot_replica.planner import HotReplicaPlanner

            if max_tokens_per_rank is None:
                logger.warning_rank0_once(
                    "MegaMoE HotReplica has no per-rank token bound. HMC may grow its workspace "
                    "during training. Set moe.mega_kernel.max_tokens_per_rank "
                    "to the maximum number of source tokens per rank after sequence parallelism."
                )
            options["expert_placement"] = MegaMoePlacementOptions(
                strategy="adaptive", planner=HotReplicaPlanner(source_token_bound=max_tokens_per_rank),
            )

        return MegaMoeExperts(
            hidden_size=hidden_size, intermediate_size=intermediate_size,
            num_experts=num_experts, top_k=top_k, ep_group=ep_group,
            activation=SwiGLUParameters(clamp_limit=limit, clamp_after_silu=clamp_after_silu),
            numerics_options=MegaMoeNumericsOptions(apply_probs_before_fc2=True),
            **options,
        )
