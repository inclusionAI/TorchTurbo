"""CANN mHC pre-mixing with a delayed pre-mix input."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


def _check_mhc_input(x: torch.Tensor) -> None:
    if x.dtype != torch.bfloat16 or x.ndim != 4 or x.size(2) != 4 or x.size(3) % 128:
        raise ValueError("CANN mHC requires BF16 [B, S, 4, D] residuals with D divisible by 128.")


class _MhcPre(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, phi, alpha, bias, premix, hc_eps, norm_eps):
        import cann_ops_transformer as kernels

        hin, post, residual, pre, before_norm, inv_rms, sums, norm = kernels.mhc_pre_sinkhorn_premix(
            x, phi, alpha, bias, premix, 4, 20, hc_eps, norm_eps, True,
        )
        ctx.save_for_backward(x, phi, alpha, bias, pre, before_norm, inv_rms, sums, norm, premix)
        ctx.hc_eps = hc_eps
        return hin, post, residual, pre

    @staticmethod
    def backward(ctx, grad_hin, grad_post, grad_residual, grad_pre):
        import cann_ops_transformer as kernels

        *saved, premix = ctx.saved_tensors
        grads = kernels.mhc_pre_sinkhorn_premix_backward(
            grad_hin.contiguous(), grad_post.contiguous(), grad_residual.contiguous(),
            *saved, premix, grad_pre.contiguous(), ctx.hc_eps,
        )
        return (*grads, None, None)


@register_op(
    op_name="mhc_pre_sinkhorn_premix",
    impl_name="npu_mhc_pre_sinkhorn_premix",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuMhcPreSinkhornPremix(OpImpl):
    def available(self) -> bool:
        try:
            import cann_ops_transformer as kernels

            return callable(kernels.mhc_pre_sinkhorn_premix) and callable(kernels.mhc_pre_sinkhorn_premix_backward)
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, x: torch.Tensor, phi: torch.Tensor, alpha: torch.Tensor, bias: torch.Tensor,
        premix: torch.Tensor, hc_eps: float, norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _check_mhc_input(x)
        return _MhcPre.apply(x, phi, alpha, bias, premix, hc_eps, norm_eps)
