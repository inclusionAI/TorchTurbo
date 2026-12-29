"""Staged route-histogram kernel, imported lazily by the dispatch op."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# One tile per program is ~2x faster, so cap the grid; it shrinks for small batches.
NUM_PROGRAMS = 512
ROUTE_TILE = 1024


@triton.jit(do_not_specialize=["NUM_ROUTES", "ROUTES_PER_PROGRAM"])
def _route_histogram_kernel(
    routes, histograms,
    NUM_ROUTES, NUM_EXPERTS: tl.constexpr,
    ROUTES_PER_PROGRAM, BLOCK_BINS: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    bins = tl.arange(0, BLOCK_BINS)
    offsets = tl.arange(0, ROUTE_TILE)
    start = program * ROUTES_PER_PROGRAM
    end = tl.minimum(start + ROUTES_PER_PROGRAM, NUM_ROUTES)
    counts = tl.zeros((BLOCK_BINS,), tl.int32)
    steered = tl.zeros((1,), tl.int32)
    for tile in range(start, end, ROUTE_TILE):
        positions = tile + offsets
        valid = positions < end
        ids = tl.load(routes + positions, mask=valid, other=-1).to(tl.int32)
        is_route = valid & (ids >= 0)
        # No discard bucket in tl.histogram, so invalid lanes go to bin 0 and are subtracted back.
        counts += tl.histogram(tl.where(is_route, ids, 0), BLOCK_BINS)
        steered += tl.sum((~is_route).to(tl.int32), axis=0)
    counts = tl.where(bins == 0, counts - steered, counts)
    base = histograms + program * NUM_EXPERTS
    tl.store(base + bins, counts, bins < NUM_EXPERTS)


def launch_route_histogram(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Count valid routes per expert id; -1 ids are ignored and counts keep the ids dtype."""
    num_routes = ids.numel()
    if not num_routes:
        return ids.new_zeros(num_experts)
    block_bins = triton.next_power_of_2(num_experts)
    num_programs = min(NUM_PROGRAMS, triton.cdiv(num_routes, ROUTE_TILE))
    routes_per_program = triton.cdiv(num_routes, num_programs * ROUTE_TILE) * ROUTE_TILE
    histograms = torch.empty((num_programs, num_experts), dtype=torch.int32, device=ids.device)
    _route_histogram_kernel[(num_programs,)](
        ids, histograms, num_routes, num_experts, routes_per_program, block_bins, ROUTE_TILE,
    )
    return torch.sum(histograms, dim=0, dtype=ids.dtype)
