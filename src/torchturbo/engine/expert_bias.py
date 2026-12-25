"""Global-batch expert load balancing at the logical step boundary."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import nn

__all__ = [
    "ExpertBiasCollectives",
    "ExpertBiasController",
    "ExpertBiasRouter",
    "prepare_expert_bias_controller",
]


class ExpertBiasRouter(Protocol):
    """Router capability used by the Engine-owned expert-bias controller."""

    enable_expert_bias: bool
    enable_expert_token_counting: bool
    num_experts: int

    def reset_local_tokens_per_expert(self) -> None: ...

    def get_local_tokens_per_expert(self) -> torch.Tensor: ...

    def update_expert_bias(
        self,
        token_counts_per_expert: torch.Tensor | None,
        rate: float,
        zero_mean: bool,
    ) -> None: ...


class ExpertBiasCollectives(Protocol):
    """Backend-provided reduction for rank-local router counts."""

    def all_reduce_sum(self, tensor: torch.Tensor) -> None: ...


class ExpertBiasController:
    """Own expert-bias policy and counts independently of the optimizer.

    Routers accumulate counts while routing each micro-batch. The Engine calls
    :meth:`update_expert_bias` once at the logical training-step boundary,
    after all micro-batches have contributed. The controller only needs the
    backend collective for the global reduction.
    """

    def __init__(
        self,
        routers: tuple[ExpertBiasRouter, ...],
        *,
        update_rate: float,
        zero_mean: bool,
        collectives: ExpertBiasCollectives | None,
    ) -> None:
        self._routers = routers
        self._sizes = tuple(router.num_experts for router in routers)
        self._rate = float(update_rate)
        self._zero_mean = bool(zero_mean)
        self._collectives = collectives
        for router in self._routers:
            router.enable_expert_token_counting = self._rate > 0

    @torch.no_grad()
    def update_expert_bias(self) -> None:
        """Update every router once from the current logical-step counts."""
        counts = None
        if self._rate > 0:
            # Routers return zero vectors before their first counted forward, so
            # empty ranks enter the same collective without a pending flag.
            totals = torch.cat(
                [router.get_local_tokens_per_expert() for router in self._routers]
            )
            if self._collectives is not None:
                self._collectives.all_reduce_sum(totals)
            counts = totals.split(self._sizes)

        for index, router in enumerate(self._routers):
            router.update_expert_bias(
                None if counts is None else counts[index],
                self._rate,
                self._zero_mean,
            )


def prepare_expert_bias_controller(
    model: nn.Module,
    *,
    update_rate: float,
    zero_mean: bool,
    collectives: ExpertBiasCollectives | None = None,
) -> ExpertBiasController | None:
    """Create the Engine-owned controller for a prepared model."""
    routers = tuple(
        module
        for module in model.modules()
        if getattr(module, "enable_expert_bias", False)
        and hasattr(module, "enable_expert_token_counting")
        and callable(getattr(module, "get_local_tokens_per_expert", None))
        and callable(getattr(module, "reset_local_tokens_per_expert", None))
        and callable(getattr(module, "update_expert_bias", None))
    )
    if not update_rate and not zero_mean:
        for router in routers:
            router.enable_expert_token_counting = False
            router.reset_local_tokens_per_expert()
        return None
    if not routers:
        return None
    return ExpertBiasController(
        routers,
        update_rate=update_rate,
        zero_mean=zero_mean,
        collectives=collectives,
    )
