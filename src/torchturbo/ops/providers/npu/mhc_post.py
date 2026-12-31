"""CANN mHC post-mixing and its backward kernel."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op
from .mhc_pre_sinkhorn_premix import _check_mhc_input


class _MhcPost(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, comb, x, post):
        ctx.save_for_backward(residual, comb, x, post)
        return torch.ops.cann_ops_transformer.mhc_post(residual, comb, x, post)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.ops.cann_ops_transformer.mhc_post_backward(grad_output.contiguous(), *ctx.saved_tensors)


@register_op(
    op_name="mhc_post",
    impl_name="npu_mhc_post",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuMhcPost(OpImpl):
    def available(self) -> bool:
        try:
            import cann_ops_transformer  # noqa: F401 -- Registers the torch.ops namespace.

            kernels = torch.ops.cann_ops_transformer
            return callable(kernels.mhc_post) and callable(kernels.mhc_post_backward)
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, residual: torch.Tensor, comb: torch.Tensor, x: torch.Tensor, post: torch.Tensor,
    ) -> torch.Tensor:
        _check_mhc_input(residual)
        return _MhcPost.apply(residual, comb, x, post)
