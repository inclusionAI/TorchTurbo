"""Shared packing and teacher probability calculations for CSA."""

from collections.abc import Callable
from itertools import pairwise

import torch
from torch.nn import functional as F

from torchturbo.utils.functools import cache


@cache
def _cached_offsets(cu_seq_lens, _version):
    return tuple(cu_seq_lens.tolist())


def csa_offsets(cu_seq_lens: torch.Tensor) -> tuple[int, ...]:
    """Share one host read across CSA providers while the boundaries are unchanged."""
    if cu_seq_lens.is_inference():
        return tuple(cu_seq_lens.tolist())
    return _cached_offsets(cu_seq_lens, cu_seq_lens._version)


@cache
def query_ranges(
    offsets: tuple[int, ...], query_offset: int, length: int,
) -> tuple[tuple[int, int, int], ...]:
    """Return sample start, first local query and end in global token coordinates."""
    end = query_offset + length
    return tuple(
        (start, max(start, query_offset), min(stop, end))
        for start, stop in pairwise(offsets)
        if start < stop and stop > query_offset and start < end
    )


def packed_csa_attention(
    gbsa: Callable[..., torch.Tensor],
    query: torch.Tensor,
    key: torch.Tensor,
    block_ids: torch.Tensor,
    counts: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    *,
    query_offset: int,
    block_size: int,
    value_dim: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Run GBSA on valid local queries and their causal KV prefixes."""
    ranges = query_ranges(csa_offsets(cu_seq_lens), query_offset, len(query))
    if not ranges:
        # Padding-only ranks still participate in the KV gather backward.
        return query.new_zeros((*query.shape[:2], value_dim)) + query[:0].sum() + key[:0].sum()

    end = ranges[-1][2]
    valid = end - query_offset
    output = gbsa(
        query[:valid], key[ranges[0][0]:end], block_ids[:valid], counts[:valid], softmax_scale,
        lengths_q=tuple(stop - left for _, left, stop in ranges),
        lengths_kv=tuple(stop - start for start, _, stop in ranges),
        value_dim=value_dim, block_size=block_size,
    )
    if valid == len(query):
        return output
    return F.pad(output, (0, 0, 0, 0, 0, len(query) - valid))


def teacher_probabilities(
    q: torch.Tensor,
    qr: torch.Tensor,
    k: torch.Tensor,
    kr: torch.Tensor,
    first: torch.Tensor,
    tail: torch.Tensor,
    scale: float,
    *,
    gather: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    chunk_size: int,
) -> torch.Tensor:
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
