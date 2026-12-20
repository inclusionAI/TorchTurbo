"""Global-batch expert load balancing at the optimizer step boundary."""

from __future__ import annotations

from typing import Any, Protocol

import torch
from torch import nn

__all__ = [
    "ExpertBiasCommunication",
    "ExpertBiasController",
    "ExpertBiasRouter",
    "install_expert_bias_finalizer",
]


class ExpertBiasRouter(Protocol):
    """Minimal router capability consumed by the optimizer finalizer."""

    enable_expert_bias: bool
    track_expert_counts: bool
    num_experts: int

    def has_expert_counts(self) -> bool: ...

    def reset_expert_counts(self) -> None: ...

    def get_expert_counts(self) -> torch.Tensor: ...

    def update_expert_bias(
        self, counts: torch.Tensor | None, rate: float, zero_mean: bool
    ) -> None: ...


class ExpertBiasCommunication(Protocol):
    """Backend-provided collectives for global expert-count feedback.

    The optimizer layer does not know whether a backend uses FSDP, a tensor
    parallel group, an expert-parallel group, or another transport. The
    backend owns that choice and exposes these two in-place reductions.
    """

    def all_reduce_max(self, tensor: torch.Tensor) -> None: ...

    def all_reduce_sum(self, tensor: torch.Tensor) -> None: ...


class ExpertBiasController:
    """Finalize router feedback once at the logical optimizer boundary.

    Megatron updates expert bias from ``finalize_model_grads`` after all
    microbatches have contributed routing counts. The equivalent TorchTurbo
    hook runs immediately before one logical optimizer step. Communication is
    supplied by the backend, so the update algorithm is shared by all
    distributed backends.
    """

    def __init__(
        self,
        routers: tuple[ExpertBiasRouter, ...],
        *,
        update_rate: float,
        zero_mean: bool,
        communication: ExpertBiasCommunication | None,
    ) -> None:
        self._routers = routers
        self._sizes = tuple(router.num_experts for router in routers)
        self._rate = float(update_rate)
        self._zero_mean = bool(zero_mean)
        self._communication = communication
        self._pending = False
        self.set_collection(True)

    def set_collection(self, enabled: bool) -> None:
        """Pause collection while the optimizer is suspended for inference."""
        self._enabled = enabled
        if not enabled:
            self._pending = False
        for router in self._routers:
            router.track_expert_counts = enabled and self._rate > 0
            if not enabled:
                router.reset_expert_counts()

    def _on_forward(self, model: nn.Module, inputs: tuple, output: Any) -> None:
        # The flag is reduced before counts so ranks with an empty local batch
        # still enter the same collectives as ranks that routed tokens.
        if self._enabled and model.training and torch.is_grad_enabled():
            self._pending = True

    @torch.no_grad()
    def finalize(
        self,
        optimizer: torch.optim.Optimizer | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> None:
        """Apply one global-batch sign update and clear transient counts."""
        if not self._enabled:
            return

        first_counts = self._routers[0].get_expert_counts()
        has_pending = torch.tensor(
            [int(self._pending)], dtype=torch.int32, device=first_counts.device
        )
        if self._communication is not None:
            self._communication.all_reduce_max(has_pending)
        if not bool(has_pending.item()):
            self._pending = False
            for router in self._routers:
                router.reset_expert_counts()
            return

        counts = None
        if self._rate > 0:
            # Flatten all router layers so one backend collective handles them.
            totals = torch.cat([router.get_expert_counts() for router in self._routers])
            if self._communication is not None:
                self._communication.all_reduce_sum(totals)
            counts = totals.split(self._sizes)
        for index, router in enumerate(self._routers):
            router.update_expert_bias(
                None if counts is None else counts[index],
                self._rate,
                self._zero_mean,
            )
        self._pending = False


def install_expert_bias_finalizer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    update_rate: float,
    zero_mean: bool,
    communication: ExpertBiasCommunication | None = None,
) -> ExpertBiasController | None:
    """Install the shared finalizer on the model and logical optimizer step."""
    routers = tuple(
        module
        for module in model.modules()
        if getattr(module, "enable_expert_bias", False)
        and callable(getattr(module, "get_expert_counts", None))
        and callable(getattr(module, "has_expert_counts", None))
        and callable(getattr(module, "reset_expert_counts", None))
        and callable(getattr(module, "update_expert_bias", None))
    )
    if not update_rate and not zero_mean:
        for router in routers:
            router.track_expert_counts = False
            router.reset_expert_counts()
        return None
    if not routers:
        return None
    controller = ExpertBiasController(
        routers,
        update_rate=update_rate,
        zero_mean=zero_mean,
        communication=communication,
    )
    # OptimizersContainer.step() delegates directly to its child optimizers.
    # Bind the finalizer to one child so mixed Muon/AdamW updates happen once
    # per logical step rather than once per child optimizer.
    children = tuple(getattr(optimizer, "optimizers", ()))
    target = children[0] if children else optimizer
    model.register_forward_hook(controller._on_forward)
    target.register_step_pre_hook(controller.finalize)
    return controller
