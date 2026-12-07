from __future__ import annotations

import torch

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="rms_norm",
    impl_name="torch_rms_norm",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchRMSNorm(OpImpl):
    def __call__(self, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + eps)
        return weight * hidden_states.to(input_dtype)


@register_op(
    op_name="grouped_rms_norm",
    impl_name="torch_grouped_rms_norm",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchGroupedRMSNorm(OpImpl):
    def _normalize(
        self, values: torch.Tensor, eps: float, group_size: int | None
    ) -> torch.Tensor:
        if group_size is not None:
            values = values.unflatten(-1, (-1, group_size))
        normalized = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + eps)
        return normalized.flatten(-2) if group_size is not None else normalized

    def __call__(
        self,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        group_size: int | None = None,
        zero_centered_weight: bool = False,
    ) -> torch.Tensor:
        """Normalize contiguous channel groups, then scale in FP32."""
        normalized = self._normalize(hidden_states.float(), eps, group_size)
        scale = weight.float()
        if zero_centered_weight:
            scale = 1.0 + scale
        return (normalized * scale).to(hidden_states.dtype)
