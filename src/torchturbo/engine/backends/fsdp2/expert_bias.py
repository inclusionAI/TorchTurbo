"""Global-batch expert load balancing for replicated FSDP2 routers."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from ....models.modules.moe.router import TopKRouter
from ...config import MoEConfig


class ExpertBiasController:
    """Apply one bias update after accumulation on the outer optimizer."""

    def __init__(
        self,
        routers: tuple[TopKRouter, ...],
        config: MoEConfig,
        group: dist.ProcessGroup | None,
    ) -> None:
        self._routers = routers
        self._sizes = tuple(router.num_experts for router in routers)
        self._rate = config.expert_bias_update_rate
        self._zero_mean = config.expert_bias_zero_mean
        self._group = group
        self._pending = False
        self.set_collection(True)

    def set_collection(self, enabled: bool) -> None:
        """Pause collection while the optimizer is suspended for inference."""
        self._enabled = enabled
        for router in self._routers:
            router.track_expert_counts = enabled and self._rate > 0

    def _on_forward(self, model: nn.Module, inputs: tuple, output: Any) -> None:
        # The training model runs on every FSDP rank, even when a local router
        # receives no tokens. DCP can call optimizer.step() without a forward.
        if self._enabled and model.training and torch.is_grad_enabled():
            self._pending = True

    @torch.no_grad()
    def _before_step(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        if not self._enabled or not self._pending:
            return
        counts = None
        if self._rate > 0:
            # Before EP dispatch, DP x SP partitions the global batch. Flatten
            # across layers so different expert counts share one reduction.
            totals = torch.cat([router.get_expert_counts() for router in self._routers])
            dist.all_reduce(totals, group=self._group)
            counts = totals.split(self._sizes)
        for index, router in enumerate(self._routers):
            router.update_expert_bias(
                None if counts is None else counts[index], self._rate, self._zero_mean
            )
        self._pending = False


def install_expert_bias_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    config: MoEConfig,
    group: dist.ProcessGroup | None,
) -> ExpertBiasController | None:
    """Bind to the optimized model, which may differ from a later reference model."""
    routers = tuple(
        module for module in model.modules()
        if isinstance(module, TopKRouter) and module.enable_expert_bias
    )
    if not config.expert_bias_update_rate and not config.expert_bias_zero_mean:
        for router in routers:
            router.track_expert_counts = False
        return None
    if not routers:
        return None
    controller = ExpertBiasController(routers, config, group)
    model.register_forward_hook(controller._on_forward)
    optimizer.register_step_pre_hook(controller._before_step)
    return controller
