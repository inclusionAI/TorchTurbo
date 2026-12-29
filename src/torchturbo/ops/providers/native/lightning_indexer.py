"""PyTorch Lightning Indexer selection and KL on packed, sample-relative TND inputs."""

from __future__ import annotations

from itertools import pairwise

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ...base import OpImpl, OpImplKind
from ...registry import register_op


def _visible_key_count(rows, query_end, key_count, residual, ratio):
    """Align local query rows to the end of the uncompressed key prefix."""
    remaining = query_end - rows - 1
    return (key_count * ratio + residual - remaining) // ratio


def _chunks(query, cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio, *, selected_only=False):
    """Align each local query suffix to the end of its uncompressed key prefix."""
    queries = pairwise(cu_seqlens_q.tolist())
    keys = pairwise(cu_seqlens_k.tolist())
    residuals = cmp_residual_k.tolist() if cmp_residual_k is not None else [0] * (cu_seqlens_q.numel() - 1)
    for (q0, q1), (k0, k1), residual in zip(queries, keys, residuals, strict=True):
        if k0 == k1:
            continue
        # KL only gathers selected keys. Bound full selection scores to 64 MiB.
        chunk = 256 if selected_only else max(1, (1 << 24) // (query.size(1) * (k1 - k0)))
        for start in range(q0, q1, chunk):
            stop = min(start + chunk, q1)
            rows = torch.arange(start, stop, device=query.device)
            visible = _visible_key_count(rows, q1, k1 - k0, residual, cmp_ratio)
            yield slice(start, stop), slice(k0, k1), visible[:, None]


def _scores(query, key, weights):
    dots = query.float() @ key.float().transpose(-1, -2)
    return (dots.relu_() * weights.float().unsqueeze(-1)).sum(dim=1)


def _write_topk(output, scores):
    count = min(output.size(-1), scores.size(-1))
    # Match the model's ascending block order and leave unused TND slots at -1.
    values, ids = scores.topk(count, sorted=False)
    ids = ids.masked_fill(values == -torch.inf, scores.size(-1)).sort(dim=-1).values
    output[:, 0, :count] = ids.masked_fill(ids == scores.size(-1), -1)


@torch.no_grad()
def _select(
    query, key, weights, topk, cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio,
    candidate_block_size, *, candidate_topk_blocks=None, candidates=None,
):
    selected = query.new_full((query.size(0), 1, topk), -1, dtype=torch.int32)
    pool = None
    if candidate_topk_blocks is not None:
        pool = selected.new_full((query.size(0), 1, candidate_topk_blocks), -1)

    for rows, keys, visible in _chunks(query, cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio):
        sample_keys = key[keys, 0]
        ids = torch.arange(sample_keys.size(0), device=query.device)
        scores = _scores(query[rows], sample_keys, weights[rows])
        scores.masked_fill_(ids >= visible, -torch.inf)
        if pool is not None:
            padded = F.pad(scores, (0, -ids.numel() % candidate_block_size), value=-torch.inf)
            groups = padded.unflatten(-1, (-1, candidate_block_size)).amax(-1)
            # Always keep the group containing the latest complete key.
            latest = (visible - 1) // candidate_block_size
            groups.masked_fill_(torch.arange(groups.size(1), device=query.device) == latest, torch.inf)
            _write_topk(pool[rows], groups)
        if candidates is not None:
            # Slot zero absorbs padding and block IDs outside this sample's key prefix.
            num_groups = (ids.numel() - 1) // candidate_block_size + 1
            keep = scores.new_zeros((visible.size(0), num_groups + 1), dtype=torch.bool)
            block_ids = candidates[rows].flatten(1).long()
            valid = (block_ids >= 0) & (block_ids < num_groups)
            keep.scatter_(1, torch.where(valid, block_ids + 1, 0), True)
            scores.masked_fill_(~keep[:, ids // candidate_block_size + 1], -torch.inf)
        _write_topk(selected[rows], scores)
    return selected, pool


@register_op(
    op_name="lightning_indexer_v2", impl_name="torch_lightning_indexer_v2",
    kind=OpImplKind.NATIVE, priority=0, devices=(),
)
class TorchLightningIndexerV2(OpImpl):
    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
        candidate_topk_blocks: int | None = None, candidate_block_size: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _select(
            query, key, weights, topk, cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio,
            candidate_block_size, candidate_topk_blocks=candidate_topk_blocks,
        )


@register_op(
    op_name="sparse_lightning_indexer", impl_name="torch_sparse_lightning_indexer",
    kind=OpImplKind.NATIVE, priority=0, devices=(),
)
class TorchSparseLightningIndexer(OpImpl):
    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, topk: int,
        candidates: torch.Tensor, *, candidate_block_size: int,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
    ) -> torch.Tensor:
        selected, _ = _select(
            query, key, weights, topk, cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio,
            candidate_block_size, candidates=candidates,
        )
        return selected


def _kl_sum(query, key, weights, slots, target, visible):
    valid = (slots >= 0) & (slots < visible)
    chosen = key[slots.masked_fill(~valid, 0).long()]
    scores = _scores(query, chosen, weights)
    # All-masked queries have zero target mass and must produce finite gradients.
    log_p = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).log_softmax(-1)
    target = target.float().masked_fill(~valid, 0)
    mass = target.sum(-1)
    terms = (torch.xlogy(target, target) - target * log_p).sum(-1)
    return (terms - torch.xlogy(mass, mass)).sum()


@register_op(
    op_name="sli_kl_loss", impl_name="torch_sli_kl_loss",
    kind=OpImplKind.NATIVE, priority=0, devices=(),
)
class TorchSliKlLoss(OpImpl):
    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
        selected: torch.Tensor, target: torch.Tensor, *,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        cmp_residual_k: torch.Tensor | None, cmp_ratio: int,
        max_seqlen_q: int, max_seqlen_k: int,
    ) -> torch.Tensor:
        """Sum mass-weighted KL, recomputing selected key rows during backward."""
        loss = query[:0].float().sum() + key[:0].sum() + weights[:0].sum()
        # Accumulate all uses of a shared key in FP32 before casting its gradient.
        key = key[:, 0].float()
        for rows, keys, visible in _chunks(
            query, cu_seqlens_q, cu_seqlens_k, cmp_residual_k, cmp_ratio, selected_only=True,
        ):
            loss = loss + checkpoint(
                _kl_sum, query[rows], key[keys], weights[rows], selected[rows, 0],
                target[rows, 0].detach(), visible, use_reentrant=False,
            )
        return loss
