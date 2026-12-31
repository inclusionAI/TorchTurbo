"""CANN sparse Lightning Indexer KL metadata and summed loss with vendor gradients."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op
from ..native.lightning_indexer import _scores, _visible_key_count
from .lightning_indexer_v2 import _tnd_indexer_options

# Cap the int64 permutation at 8 MiB for packed [T, 1, topk] selections.
_SORT_ELEMENTS = 1 << 20


def _compact_slots(
    selected: torch.Tensor, target: torch.Tensor, options: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the same causal key and target pairs for CANN and log-probability recovery."""
    cu_q, cu_k = options["cu_seqlens_q"], options["cu_seqlens_k"]
    residuals = options["cmp_residual_k"]
    queries = torch.arange(selected.size(0), device=selected.device)
    samples = torch.bucketize(queries, cu_q[1:], right=True)
    offsets = cu_k[samples]
    visible = _visible_key_count(
        queries, cu_q[samples + 1], cu_k[samples + 1] - offsets,
        residuals[samples] if residuals is not None else 0, options["cmp_ratio"],
    )
    topk = selected.size(-1)
    chunk_rows = max(1, _SORT_ELEMENTS // max(1, topk))
    slots = torch.arange(topk, device=selected.device, dtype=torch.float32)
    invalid_slots = slots + topk
    indices = selected.new_empty(selected.shape)
    probabilities = target.new_empty(target.shape, dtype=torch.float32)
    for start in range(0, selected.size(0), chunk_rows):
        rows = slice(start, start + chunk_rows)
        invalid = (selected[rows] < 0) | (selected[rows] >= visible[rows, None, None])
        order = torch.where(invalid, invalid_slots, slots).argsort(dim=-1)
        torch.gather(selected[rows].masked_fill(invalid, -1), -1, order, out=indices[rows])
        torch.gather(target[rows].float().masked_fill(invalid, 0), -1, order, out=probabilities[rows])
        del order
    return indices, probabilities, offsets


def _log_probabilities(distribution, target, query, key, weights, indices, offsets):
    # Ignore unused slots, including kernels that leave their probabilities undefined.
    predicted = torch.where(target > 0, distribution.float(), 1.0)
    # Subnormal or zero probabilities have lost precision. Recover only those
    # rows from their selected logits, in bounded chunks of the packed batch.
    underflow = predicted[:, 0] < torch.finfo(predicted.dtype).tiny
    rows = underflow.any(-1).nonzero().flatten()
    log_p = predicted.masked_fill_(underflow[:, None], 1.0).log_()
    for start in range(0, rows.numel(), 32):
        batch = rows[start:start + 32]
        slots = indices[batch, 0]
        positions = offsets[batch, None] + slots.clamp_min(0)
        scores = _scores(query[batch], key[positions.long(), 0], weights[batch])
        recovered = scores.masked_fill_(slots < 0, -torch.inf).log_softmax(-1)
        log_p[batch, 0] = torch.where(underflow[batch], recovered, log_p[batch, 0])
    return log_p


class _IndexerKLSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weights, selected, target, metadata, options):
        import cann_ops_transformer as kernels

        indices, target, offsets = _compact_slots(selected, target, options)
        dq, dk, dw, distribution = kernels.sparse_lightning_indexer_kl_loss_grad(
            query.contiguous(), key.contiguous(), weights.contiguous(),
            indices, target, metadata=metadata, **options,
        )
        ctx.save_for_backward(dq, dk, dw)
        log_p = _log_probabilities(distribution, target, query, key, weights, indices, offsets)
        # CANN differentiates Z * KL(target / Z || predicted), with Z per query.
        mass = target.sum(dim=-1)
        terms = (torch.xlogy(target, target) - target * log_p).sum(dim=-1)
        return (terms - torch.xlogy(mass, mass)).sum()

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
    @staticmethod
    def validate_packed_layout(*, dtype: torch.dtype, head_dim: int, topk: int) -> None:
        if dtype != torch.bfloat16:
            raise ValueError("CANN Indexer KL requires BF16.")
        if head_dim != 128 or topk not in (512, 1024, 2048, 4096, 8192):
            raise ValueError("CANN Indexer KL requires index_head_dim=128 and top-k in {512,1024,2048,4096,8192}.")

    def available(self) -> bool:
        try:
            import cann_ops_transformer as kernels

            return callable(kernels.sparse_lightning_indexer_kl_loss_grad) and callable(
                kernels.sparse_lightning_indexer_kl_loss_grad_metadata
            )
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
        selected: torch.Tensor, target: torch.Tensor, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
        max_seqlen_q: int, max_seqlen_k: int,
    ) -> torch.Tensor:
        """Sum mass-weighted KL over packed queries using the same mask for both kernels."""
        import cann_ops_transformer as kernels

        options = _tnd_indexer_options(cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio)
        metadata = kernels.sparse_lightning_indexer_kl_loss_grad_metadata(
            query.size(1), key.size(1), query.size(-1), batch_size=cu_seqlens_q.numel() - 1,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k, topk=selected.size(-1), **options,
        )
        return _IndexerKLSum.apply(
            query.bfloat16(), key.bfloat16(), weights, selected, target.detach(), metadata, options,
        )
