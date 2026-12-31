from __future__ import annotations

import torch
import torch.nn.functional as F

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="rms_norm",
    impl_name="torch_fused_rms_norm",
    kind=OpImplKind.CUSTOM,
    priority=-1,
    devices=(TurboDevice.CUDA,),
)
class TorchFusedRMSNorm(OpImpl):
    """Fused CUDA RMSNorm backed by native ``torch.nn.functional.rms_norm``.

    Replaces the 5-op eager FP32 cast/pow/mean/rsqrt/mul chain in
    :class:`TorchRMSNorm` with a single fused CUDA kernel. Registered with
    ``priority=-1`` so it is opt-in via
    ``engine_config.ops.overrides.rms_norm: torch_fused_rms_norm``.
    """

    def available(self) -> bool:
        return hasattr(F, "rms_norm") and torch.cuda.is_available()

    def __call__(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, eps)
