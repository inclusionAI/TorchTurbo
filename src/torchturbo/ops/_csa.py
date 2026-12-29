"""Packed sample boundaries shared by CSA selection and attention."""

from itertools import pairwise

import torch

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
