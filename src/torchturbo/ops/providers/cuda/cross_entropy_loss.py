from __future__ import annotations

import torch
import torch.nn.functional as F

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="cross_entropy_loss",
    impl_name="flash_attn_cross_entropy_loss",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.CUDA,),
)
class FlashAttnCrossEntropyLoss(OpImpl):
    def available(self) -> bool:
        try:
            from flash_attn.ops.triton.cross_entropy import (  # noqa: F401
                cross_entropy_loss,
            )
        except ImportError:
            return False
        return True

    def __call__(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        reduction: str = "sum",
        ignore_index: int = -100,
    ):
        if reduction != "sum":
            return F.cross_entropy(
                logits,
                labels,
                reduction=reduction,
                ignore_index=ignore_index,
            )

        from flash_attn.ops.triton.cross_entropy import (
            cross_entropy_loss as fa_cross_entropy_loss,
        )

        loss, _ = fa_cross_entropy_loss(logits, labels, ignore_index=ignore_index)
        if isinstance(loss, tuple):
            loss = loss[0]
        if loss.dim() > 0:
            loss = loss.sum()
        return loss


@register_op(
    op_name="cross_entropy_loss",
    impl_name="flash_attn_token_ce",
    kind=OpImplKind.CUSTOM,
    priority=-1,  # Keep auto selection on the existing provider.
    devices=(TurboDevice.CUDA,),
)
class FlashAttnTokenCE(FlashAttnCrossEntropyLoss):
    """Opt in to unreduced Flash CE for weighted language-model targets."""

    def __call__(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        reduction: str = "sum",
        ignore_index: int = -100,
    ):
        if (
            reduction != "none"
            or logits.ndim != 2
            or logits.dtype != torch.float32
            or labels.ndim != 1
            or labels.dtype != torch.long
        ):
            return super().__call__(
                logits, labels, reduction=reduction, ignore_index=ignore_index
            )

        from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

        losses, _ = cross_entropy_loss(
            logits, labels.contiguous(), ignore_index=ignore_index
        )
        return losses
