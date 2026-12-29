"""Portable packed sparse operators for compressed sparse attention.

Indices are local to each packed key segment. Compressed indexer keys become
visible only after their entire block is available (right-down causal mask).
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise

import torch

from ..._csa import csa_offsets
from ...base import OpImpl, OpImplKind
from ...registry import register_op


def _csa_samples(
    cu_seq_lens: torch.Tensor, query_offset: int, length: int, block_size: int,
) -> Iterator[tuple[slice, slice, int]]:
    """Yield local queries, complete keys and the first query position per sample."""
    key_start = 0
    for start, stop in pairwise(csa_offsets(cu_seq_lens)):
        left = max(query_offset, start)
        right = min(query_offset + length, stop)
        num_keys = (right - start) // block_size
        if left < right and num_keys:
            rows = slice(left - query_offset, right - query_offset)
            yield rows, slice(key_start, key_start + num_keys), left - start
        key_start += (stop - start) // block_size


@torch.no_grad()
def _select_blocks(q, k, w, topk, samples, block_size):
    """Select sample-local blocks using FP32 weighted ReLU dot products."""
    out = q.new_full((len(q), topk), -1, dtype=torch.int32)
    with torch.autocast(device_type=q.device.type, enabled=False):
        for rows, keys, prefix in samples:
            sample_keys = k[keys].float()
            width = min(topk, len(sample_keys))
            blocks = torch.arange(len(sample_keys), device=q.device)
            for start in range(rows.start, rows.stop, 32):
                end = min(start + 32, rows.stop)
                logits = torch.einsum("thd,kd->thk", q[start:end].float(), sample_keys)
                scores = (logits.relu() * w[start:end].float().unsqueeze(-1)).sum(1)
                positions = torch.arange(start, end, device=q.device) - rows.start + prefix
                visible = (positions + 1) // block_size
                scores.masked_fill_(blocks >= visible[:, None], -torch.inf)
                values, indices = scores.topk(width, dim=-1)
                out[start:end, :width] = indices.masked_fill(~values.isfinite(), -1).int()
    return out


def _indexer_kl_loss(q, k, w, indices, target, samples, block_size):
    """Sum KL over selected slots without propagating gradients to the teacher."""
    with torch.autocast(device_type=q.device.type, enabled=False):
        total = q[:0].float().sum() + k[:0].float().sum() + w[:0].float().sum()
        for rows, keys, prefix in samples:
            sample_keys = k[keys]
            for start in range(rows.start, rows.stop, 8):
                end = min(start + 8, rows.stop)
                ids = indices[start:end].long()
                positions = torch.arange(start, end, device=q.device) - rows.start + prefix
                visible = (positions + 1) // block_size
                valid = (ids >= 0) & (ids < visible[:, None]) & (ids < len(sample_keys))
                selected = sample_keys[ids.masked_fill(~valid, 0)].float()
                logits = torch.einsum("thd,tkd->thk", q[start:end].float(), selected).relu()
                scores = (logits * w[start:end].float().unsqueeze(-1)).sum(1)
                scores = scores.masked_fill(~valid, torch.finfo(torch.float32).min)
                pred = scores.softmax(-1).masked_fill(~valid, 0)
                teacher = target[start:end].detach().float().masked_fill(~valid, 0)
                total = total + (teacher * (teacher.clamp_min(1e-10).log() - pred.clamp_min(1e-10).log())).sum()
        return total


@register_op(
    op_name="csa_indexer",
    impl_name="torch_csa_indexer",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchCsaIndexer(OpImpl):
    def __call__(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        weights: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        *,
        query_offset: int,
        block_size: int,
        topk: int,
        train_indexer: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
        samples = _csa_samples(cu_seq_lens, query_offset, len(query), block_size)
        selected = _select_blocks(query, keys, weights, topk, samples, block_size)
        counts = selected.ge(0).sum(1, dtype=torch.int32)
        # GBSA expects ascending IDs. KL must retain the original top-k slot order.
        ids = selected.masked_fill(selected < 0, len(keys)).sort(dim=1).values
        ids.masked_fill_(ids == len(keys), -1)
        student = (query, keys, weights, selected) if train_indexer else None
        return ids, counts, student


@register_op(
    op_name="csa_indexer_kl_loss",
    impl_name="torch_csa_indexer_kl_loss",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchCsaIndexerKlLoss(OpImpl):
    def __call__(
        self, query: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor,
        indices: torch.Tensor, target: torch.Tensor, cu_seq_lens: torch.Tensor,
        *, query_offset: int, block_size: int,
    ) -> torch.Tensor:
        samples = _csa_samples(cu_seq_lens, query_offset, len(query), block_size)
        return _indexer_kl_loss(query, keys, weights, indices, target, samples, block_size)


def _gather_teacher_keys(keys, rope, first, tail):
    offsets = torch.arange(tail.size(1) + 1, device=first.device)
    tokens = (first[..., None] + offsets).flatten(1)
    tokens = torch.cat((tokens, tail), dim=1)
    return keys[tokens], rope[tokens]


def _teacher_probabilities(
    q, qr, k, kr, first, tail, scale, *, gather=_gather_teacher_keys, chunk_size=8,
):
    """Average token probabilities over heads, then max-pool and normalize blocks.

    The partial tail affects the token softmax but never occupies a block slot.
    """
    block_size = tail.size(1) + 1
    out = q.new_zeros(first.shape)
    with torch.autocast(device_type=q.device.type, enabled=False):
        for start in range(0, len(q), chunk_size):
            rows = slice(start, start + chunk_size)
            blocks, tokens = first[rows], tail[rows]
            keys, rope = gather(k, kr, blocks.clamp_min(0), tokens.clamp_min(0))
            logits = torch.bmm(keys, q[rows].transpose(1, 2)) + torch.bmm(rope, qr[rows].transpose(1, 2))
            valid = torch.cat((blocks.ge(0).repeat_interleave(block_size, dim=1), tokens.ge(0)), dim=1)
            logits = logits.transpose(1, 2) * scale
            logits.masked_fill_(~valid[:, None], torch.finfo(torch.float32).min)
            probs = logits.softmax(-1).mean(1)
            full = probs[:, :blocks.size(1) * block_size].unflatten(1, (-1, block_size))
            pooled = full.amax(-1).masked_fill(blocks < 0, 0)
            out[rows] = pooled / pooled.sum(-1, keepdim=True).clamp_min(1e-10)
    return out


@register_op(
    op_name="csa_kl_target",
    impl_name="torch_csa_kl_target",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchCsaKlTarget(OpImpl):
    @torch.no_grad()
    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, indices: torch.Tensor, cu_seq_lens: torch.Tensor,
        *, query_offset: int, block_size: int, value_dim: int, softmax_scale: float,
    ) -> torch.Tensor:
        """Compute teacher probabilities for each sample independently."""
        out = query.new_zeros(indices.shape, dtype=torch.float32)
        k, kr = key[:, 0].float().tensor_split((value_dim,), dim=-1)
        offsets = torch.arange(block_size - 1, device=query.device)
        for rows, _, prefix in _csa_samples(cu_seq_lens, query_offset, len(query), block_size):
            q, qr = query[rows].float().tensor_split((value_dim,), dim=-1)
            start = query_offset + rows.start - prefix
            ids = indices[rows].long()
            first = (start + ids * block_size).masked_fill(ids < 0, -1)
            end = torch.arange(len(q), device=query.device) + prefix + 1
            tail = start + (end // block_size * block_size)[:, None] + offsets
            tail.masked_fill_(tail >= start + end[:, None], -1)
            out[rows] = _teacher_probabilities(q, qr, k, kr, first, tail, softmax_scale)
        return out
