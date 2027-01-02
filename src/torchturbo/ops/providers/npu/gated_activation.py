# Copyright (c) 2026, Ant Group. All rights reserved.

"""``gated_activation`` provider backed by one fused Triton kernel.

The kernel module is imported only inside ``available()``/``__call__``, so a
broken Triton install just lowers ``available()`` to False and the registry
picks the priority-0 native impl; unsupported input raises ``ValueError``
instead of silently falling back.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="gated_activation",
    impl_name="npu_triton_gated_activation",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuTritonGatedActivation(OpImpl):
    """One-pass fused gated activation (silu + clamps) in a single kernel."""

    def available(self) -> bool:
        """True iff the isolated Triton kernel module imports cleanly."""
        try:
            from ._kernels.triton_gated_activation import (  # noqa: F401
                launch_triton_gated_activation,
            )
        except Exception:
            return False
        return True

    def __call__(
        self,
        x: torch.Tensor,
        *,
        activation_func: Callable[[torch.Tensor], torch.Tensor],
        limit: float = 0.0,
        clamp_gate_after_activation: bool = False,
    ) -> torch.Tensor:
        from ._kernels.triton_gated_activation import (
            launch_triton_gated_activation,
        )
        return launch_triton_gated_activation(
            x,
            activation_func=activation_func,
            limit=limit,
            clamp_gate_after_activation=clamp_gate_after_activation,
        )
