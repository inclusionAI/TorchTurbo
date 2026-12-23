"""Global-batch expert load balancing at the optimizer step boundary."""

from __future__ import annotations

from typing import Any, Protocol

import torch
from torch import nn

__all__ = [
    "ExpertBiasCollectives",
    "ExpertBiasController",
    "ExpertBiasRouter",
    "install_expert_bias",
]


class ExpertBiasRouter(Protocol):
    """Minimal router capability consumed by the controller update.

    ``get_local_tokens_per_expert()`` returns a rank-local vector of shape
    ``[num_experts]`` holding valid routed-token counts indexed by global
    expert id. It is summed across ranks at the optimizer boundary.
    """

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
    """Backend-provided collectives for global expert-count feedback.

    The optimizer layer does not know whether a backend uses FSDP, a tensor
    parallel group, an expert-parallel group, or another transport. The
    backend owns that choice and exposes one in-place reduction.
    """

    def all_reduce_sum(self, tensor: torch.Tensor) -> None: ...


class ExpertBiasController:
    """Finalize router feedback once at the logical optimizer boundary.

    Megatron updates expert bias from ``finalize_model_grads`` after all
    microbatches have contributed routing counts. The equivalent TorchTurbo
    hook runs immediately before one logical optimizer step. Collectives are
    supplied by the backend, so the update algorithm is shared by all
    distributed backends.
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
        self._pending = False
        self.set_collection(True)

    def set_collection(self, enabled: bool) -> None:
        """Pause collection while the optimizer is suspended for inference."""
        self._enabled = enabled
        if not enabled:
            self._pending = False
        for router in self._routers:
            router.enable_expert_token_counting = (
                enabled and self._rate > 0
            )
            if not enabled:
                router.reset_local_tokens_per_expert()

    def _on_forward(self, *_args: Any) -> None:
        # TorchTurbo runs post-training SFT/RL, so a grad-enabled forward is a
        # training forward. Keep a rank-local flag so an empty rank can join
        # the same global reduction as ranks that routed tokens.
        if self._enabled and torch.is_grad_enabled():
            self._pending = True

    @torch.no_grad()
    def apply_global_token_feedback(
        self,
        optimizer: torch.optim.Optimizer | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> None:
        """Apply one global-batch sign update and clear transient counts."""
        if not self._enabled:
            return

        # Append the pending flag to the count vector so distributed ranks use
        # one collective at this optimizer boundary.  The flag is summed rather
        # than max-reduced because only its zero/non-zero state is needed.
        totals = torch.cat([router.get_local_tokens_per_expert() for router in self._routers])
        if self._collectives is not None:
            pending = totals.new_tensor([int(self._pending)])
            payload = torch.cat((totals, pending))
            self._collectives.all_reduce_sum(payload)
            has_pending = bool(payload[-1].item())
            totals = payload[:-1]
        else:
            has_pending = self._pending

        if not has_pending:
            self._pending = False
            for router in self._routers:
                router.reset_local_tokens_per_expert()
            return

        counts = None
        if self._rate > 0:
            # ``totals`` already contains the global counts when a backend
            # collective is available.  Empty ranks contributed zero vectors.
            counts = totals.split(self._sizes)
        for index, router in enumerate(self._routers):
            router.update_expert_bias(
                None if counts is None else counts[index],
                self._rate,
                self._zero_mean,
            )
        self._pending = False


def install_expert_bias(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    update_rate: float,
    zero_mean: bool,
    collectives: ExpertBiasCollectives | None = None,
) -> ExpertBiasController | None:
    """Install the shared expert-bias update on the model and optimizer."""
    routers = tuple(
        module
        for module in model.modules()
        if getattr(module, "enable_expert_bias", False)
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
    controller = ExpertBiasController(
        routers,
        update_rate=update_rate,
        zero_mean=zero_mean,
        collectives=collectives,
    )
    # OptimizersContainer.step() delegates directly to its child optimizers.
    # Bind the update to one child so mixed Muon/AdamW updates happen once
    # per logical step rather than once per child optimizer.
    children = tuple(getattr(optimizer, "optimizers", ()))
    target = children[0] if children else optimizer
    model.register_forward_hook(controller._on_forward)
    target.register_step_pre_hook(controller.apply_global_token_feedback)
    return controller
