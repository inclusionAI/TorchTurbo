from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op
from ..native.rms_norm import TorchGroupedRMSNorm


def _npu_rms_norm_available() -> bool:
    try:
        from torch_npu import npu_rms_norm  # noqa: F401
    except ImportError:
        return False
    return True


@register_op(
    op_name="rms_norm",
    impl_name="npu_rms_norm",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuRMSNorm(OpImpl):
    def available(self) -> bool:
        return _npu_rms_norm_available()

    def __call__(self, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float):
        from torch_npu import npu_rms_norm

        return npu_rms_norm(hidden_states, weight, eps)[0]


@register_op(
    op_name="grouped_rms_norm",
    impl_name="npu_grouped_rms_norm",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuGroupedRMSNorm(TorchGroupedRMSNorm):
    def available(self) -> bool:
        return _npu_rms_norm_available()

    def _normalize(
        self, values: torch.Tensor, eps: float, group_size: int | None
    ) -> torch.Tensor:
        if group_size is None:
            return super()._normalize(values, eps, group_size)

        from torch_npu import npu_rms_norm

        rows = values.reshape(-1, group_size)
        weight = values.new_ones(group_size)
        return npu_rms_norm(rows, weight, eps)[0].reshape_as(values)
