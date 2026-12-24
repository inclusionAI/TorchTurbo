"""CANN sparse Lightning Indexer KL metadata and summed loss with vendor gradients."""

from __future__ import annotations

from typing import Any

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="sli_kl_loss_grad_metadata",
    impl_name="npu_sli_kl_loss_grad_metadata",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuSliKlLossGradMetadata(OpImpl):
    def available(self) -> bool:
        try:
            import cann_ops_transformer as kernels

            return callable(kernels.sparse_lightning_indexer_kl_loss_grad_metadata)
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, num_heads_q: int, num_heads_k: int, head_dim: int, **kwargs: Any,
    ) -> torch.Tensor:
        from cann_ops_transformer import sparse_lightning_indexer_kl_loss_grad_metadata

        return sparse_lightning_indexer_kl_loss_grad_metadata(num_heads_q, num_heads_k, head_dim, **kwargs)


class _IndexerKLSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weights, selected, target, metadata, options):
        import cann_ops_transformer as kernels

        # The kernel reads the valid prefix. Keep the target paired with its
        # selected slot while moving invalid slots to the end.
        slots = torch.arange(selected.size(-1), device=selected.device, dtype=torch.float32)
        permutation = (slots + (selected < 0) * selected.size(-1)).argsort(dim=-1)
        indices = selected.gather(-1, permutation).contiguous()
        target = target.gather(-1, permutation).float().contiguous()
        dq, dk, dw, distribution = kernels.sparse_lightning_indexer_kl_loss_grad(
            query.contiguous(), key.contiguous(), weights.contiguous(),
            indices, target, metadata=metadata, **options,
        )
        ctx.save_for_backward(dq, dk, dw)
        predicted = torch.where(target > 0, distribution.float(), 1.0).clamp_min(1e-30)
        return (torch.xlogy(target, target) - target * predicted.log()).sum()

    @staticmethod
    def backward(ctx, grad_output):
        dq, dk, dw = ctx.saved_tensors
        return dq * grad_output, dk * grad_output, dw * grad_output, None, None, None, None


@register_op(
    op_name="sli_kl_loss",
    impl_name="npu_sli_kl_loss",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuSliKlLoss(OpImpl):
    def available(self) -> bool:
        try:
            import cann_ops_transformer as kernels

            return callable(kernels.sparse_lightning_indexer_kl_loss_grad)
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
        selected: torch.Tensor, target: torch.Tensor, *, metadata: torch.Tensor, **kwargs: Any,
    ) -> torch.Tensor:
        """Return the unnormalized numerator. The training engine normalizes supervised tokens."""
        return _IndexerKLSum.apply(query, key, weights, selected, target.detach(), metadata, kwargs)
