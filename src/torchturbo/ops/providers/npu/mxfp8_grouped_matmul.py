"""TorchAO MXFP8 grouped projections on Ascend."""

from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op

if TYPE_CHECKING:
    from torchao.mxfp8 import MXFP8LinearConfig


@register_op(
    op_name="mxfp8_grouped_matmul",
    impl_name="torchao_npu_mxfp8_grouped_matmul",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class TorchAOMXFP8GroupedMatmul(OpImpl):
    def available(self) -> bool:
        return find_spec("torchao_ascend") is not None or find_spec("torchao_npu") is not None

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, *, recipe: MXFP8LinearConfig,
    ) -> torch.Tensor:
        """Multiply [M, K] by packed [E, K, N] using cumulative expert offsets."""
        from torchao.mxfp8 import mx_quant_group_gemm

        return mx_quant_group_gemm(
            x, weight, offsets, recipe, grad_enabled=torch.is_grad_enabled(), group_list_type=0,
        )
