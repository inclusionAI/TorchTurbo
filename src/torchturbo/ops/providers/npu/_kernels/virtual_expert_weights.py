# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Adapted from Megatron-LM's
# megatron/core/transformer/moe/ops/virtual_expert_triton.py.

"""Direct Ascend SHMEM transport, imported only when the NPU provider executes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


_ELEMENT_TYPES = {
    torch.float16: tl.float16, torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32, torch.float64: tl.float64,
}


@triton.jit
def _push_fc_layer(
    weight_ptrs, copies, peer_ptrs, entries, mine, ordinal, active, program, rank,
    NUM_LOCAL_EXPERTS: tl.constexpr, DTYPE: tl.constexpr,
    ELEMENTS: tl.constexpr, ARENA_OFFSET: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr, BLOCK: tl.constexpr,
):
    NUM_TILES: tl.constexpr = (ELEMENTS + BLOCK - 1) // BLOCK
    # Divide active replicas into contiguous segments to fill the device even
    # when the plan contains only one copy. Adjacent programs vary the peer first.
    safe_active = tl.maximum(active, 1)
    segments = tl.maximum(NUM_PROGRAMS // safe_active, 1)
    lanes = tl.arange(0, BLOCK)
    for unit in range(program, active * segments, NUM_PROGRAMS):
        replica = unit % safe_active
        segment = unit // safe_active
        entry = tl.sum(tl.where(mine & (ordinal == replica), entries, 0), axis=0)
        peer = entry // NUM_LOCAL_EXPERTS
        slot = (entry % NUM_LOCAL_EXPERTS).to(tl.int64)
        expert = tl.load(copies + entry) - rank * NUM_LOCAL_EXPERTS
        arena = tl.load(peer_ptrs + peer).to(tl.pointer_type(DTYPE))
        source = tl.load(weight_ptrs + expert).to(tl.pointer_type(DTYPE))
        destination = arena + ARENA_OFFSET + slot * ELEMENTS
        start = segment * NUM_TILES // segments
        end = (segment + 1) * NUM_TILES // segments
        for tile in range(start, tl.minimum(end, ELEMENTS // BLOCK)):
            tile_base = tile.to(tl.int64) * BLOCK
            # Preserve contiguous offsets so Ascend can use DMA transfers.
            values = tl.load(source + tile_base + lanes)
            tl.store(destination + tile_base + lanes, values)
        if ELEMENTS % BLOCK != 0:
            if (start <= ELEMENTS // BLOCK) & (ELEMENTS // BLOCK < end):
                tile_base = (ELEMENTS // BLOCK) * BLOCK
                valid = lanes < ELEMENTS % BLOCK
                offsets = tl.where(valid, lanes, 0)
                values = tl.load(source + tile_base + offsets, valid, other=0)
                tl.store(destination + tile_base + offsets, values, valid)


# Keep rank dynamic so all EP ranks share one compiled transport kernel.
@triton.jit(do_not_specialize=["rank"])
def _push_weights_kernel(
    fc1_ptrs, fc2_ptrs, copies, peer_ptrs, rank,
    EP_SIZE: tl.constexpr, NUM_LOCAL_EXPERTS: tl.constexpr,
    DTYPE: tl.constexpr,
    FC1_ELEMENTS: tl.constexpr, FC2_ELEMENTS: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr, BLOCK_PLAN: tl.constexpr,
    FC1_BLOCK: tl.constexpr, FC2_BLOCK: tl.constexpr,
):
    peer_ptrs = peer_ptrs.to(tl.pointer_type(tl.int64))
    program = tl.program_id(0)
    entries = tl.arange(0, BLOCK_PLAN)
    planned = entries < EP_SIZE * NUM_LOCAL_EXPERTS
    # Keep masked addresses inside the allocation on Ascend.
    load_entries = tl.where(planned, entries, 0)
    experts = tl.load(copies + load_entries, planned, other=-1)
    mine = planned & (experts >= rank * NUM_LOCAL_EXPERTS)
    mine &= experts < (rank + 1) * NUM_LOCAL_EXPERTS
    ordinal = tl.cumsum(mine.to(tl.int32), axis=0) - 1
    active = tl.sum(mine.to(tl.int32), axis=0)

    # Compact the plan once, then sweep each FC section with its own geometry.
    if FC1_ELEMENTS > 0:
        _push_fc_layer(
            fc1_ptrs, copies, peer_ptrs, entries, mine, ordinal, active, program,
            rank, NUM_LOCAL_EXPERTS, DTYPE, FC1_ELEMENTS, 0, NUM_PROGRAMS, FC1_BLOCK,
        )
    if FC2_ELEMENTS > 0:
        _push_fc_layer(
            fc2_ptrs, copies, peer_ptrs, entries, mine, ordinal, active, program,
            rank, NUM_LOCAL_EXPERTS, DTYPE, FC2_ELEMENTS,
            NUM_LOCAL_EXPERTS * FC1_ELEMENTS, NUM_PROGRAMS, FC2_BLOCK,
        )


@triton.jit
def _reduce_fc_tile(
    owner, peer_buffer, peer_ptrs, entries, sources, ordinal, num_sources, tile_base,
    NUM_LOCAL_EXPERTS: tl.constexpr, ELEMENTS: tl.constexpr,
    ARENA_OFFSET: tl.constexpr, BLOCK: tl.constexpr, IS_TAIL: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK)
    destination = owner + tile_base
    if IS_TAIL:
        valid = lanes < ELEMENTS % BLOCK
        offsets = tl.where(valid, lanes, 0)
        accumulated = tl.load(destination + offsets, valid, other=0).to(tl.float32)
    else:
        accumulated = tl.load(destination + lanes).to(tl.float32)
    # Start from the owner gradient, then add peer slots in destination order.
    for source in range(num_sources):
        entry = tl.sum(tl.where(sources & (ordinal == source), entries, 0), axis=0)
        peer = entry // NUM_LOCAL_EXPERTS
        slot = (entry % NUM_LOCAL_EXPERTS).to(tl.int64)
        arena = tl.load(peer_ptrs + peer).to(tl.pointer_type(peer_buffer.dtype.element_ty))
        address = arena + ARENA_OFFSET + slot * ELEMENTS + tile_base
        if IS_TAIL:
            values = tl.load(address + offsets, valid, other=0)
        else:
            values = tl.load(address + lanes)
        accumulated += values.to(tl.float32)
    if IS_TAIL:
        tl.store(destination + offsets, accumulated.to(owner.dtype.element_ty), valid)
    else:
        tl.store(destination + lanes, accumulated.to(owner.dtype.element_ty))


@triton.jit(do_not_specialize=["rank"])
def _reduce_gradients_kernel(
    grad_ptrs, peer_buffer, copies, peer_ptrs, rank,
    EP_SIZE: tl.constexpr, NUM_LOCAL_EXPERTS: tl.constexpr,
    DTYPE: tl.constexpr, ELEMENTS: tl.constexpr, ARENA_OFFSET: tl.constexpr,
    NUM_TILES: tl.constexpr, PROGRAMS_PER_EXPERT: tl.constexpr,
    BLOCK_PLAN: tl.constexpr, BLOCK: tl.constexpr,
):
    peer_ptrs = peer_ptrs.to(tl.pointer_type(tl.int64))
    program = tl.program_id(0)
    expert = program // PROGRAMS_PER_EXPERT
    owner = tl.load(grad_ptrs + expert).to(tl.pointer_type(DTYPE))
    segment = program % PROGRAMS_PER_EXPERT
    entries = tl.arange(0, BLOCK_PLAN)
    planned = entries < EP_SIZE * NUM_LOCAL_EXPERTS
    load_entries = tl.where(planned, entries, 0)
    experts = tl.load(copies + load_entries, planned, other=-1)
    sources = planned & (experts == rank * NUM_LOCAL_EXPERTS + expert)
    ordinal = tl.cumsum(sources.to(tl.int32), axis=0) - 1
    num_sources = tl.sum(sources.to(tl.int32), axis=0)

    start = segment * NUM_TILES // PROGRAMS_PER_EXPERT
    end = (segment + 1) * NUM_TILES // PROGRAMS_PER_EXPERT
    end = tl.where(num_sources > 0, end, start)
    for tile in range(start, tl.minimum(end, ELEMENTS // BLOCK)):
        tile_base = tile.to(tl.int64) * BLOCK
        _reduce_fc_tile(
            owner, peer_buffer, peer_ptrs, entries, sources, ordinal, num_sources,
            tile_base, NUM_LOCAL_EXPERTS, ELEMENTS, ARENA_OFFSET,
            BLOCK, False,
        )
    if ELEMENTS % BLOCK != 0:
        if (start <= ELEMENTS // BLOCK) & (ELEMENTS // BLOCK < end):
            _reduce_fc_tile(
                owner, peer_buffer, peer_ptrs, entries, sources, ordinal, num_sources,
                (ELEMENTS // BLOCK) * BLOCK, NUM_LOCAL_EXPERTS,
                ELEMENTS, ARENA_OFFSET, BLOCK, True,
            )


def check_expert_pointer_row(row: torch.Tensor, count: int, device: torch.device) -> None:
    if row.shape != (count,) or row.dtype != torch.int64 or row.device != device or not row.is_contiguous():
        raise ValueError(f"Expected a contiguous int64 pointer row of shape ({count},) on {device}.")


def push_weights(
    fc1_ptrs: torch.Tensor,
    fc2_ptrs: torch.Tensor,
    copies: torch.Tensor,
    peer_ptrs: int,
    rank: int,
    *,
    elements: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    """Push contiguous native FC matrices into the plan's peer replica slots.

    Each FC row holds one local address per expert. Each peer address points
    to an arena holding all FC1 slots followed by all FC2 slots in dtype.
    """
    ep_size, num_local_experts = copies.shape
    block_plan = triton.next_power_of_2(ep_size * num_local_experts)
    elements1, elements2 = elements
    if elements1 + elements2 == 0:
        return
    # Leave UB space for plan vectors and compiler-generated buffering.
    block1 = min(4096, triton.next_power_of_2(max(elements1, 1)))
    block2 = min(4096, triton.next_power_of_2(max(elements2, 1)))
    num_tiles = max(triton.cdiv(elements1, block1), triton.cdiv(elements2, block2))
    num_programs = min(32, ep_size * num_local_experts * num_tiles)
    _push_weights_kernel[(num_programs,)](
        fc1_ptrs, fc2_ptrs, copies, peer_ptrs, rank, ep_size, num_local_experts,
        _ELEMENT_TYPES[dtype], elements1, elements2, num_programs, block_plan, block1, block2,
    )


def reduce_fc_gradients(
    grad_ptrs: torch.Tensor,
    grad_buffer: torch.Tensor,
    copies: torch.Tensor,
    peer_ptrs: int,
    rank: int,
    arena_offset: int,
    *,
    elements: int,
    dtype: torch.dtype,
) -> None:
    """Accumulate published peer slots into the owner gradient in FP32."""
    num_local_experts = grad_ptrs.numel()
    if elements == 0:
        return
    block = min(4096, triton.next_power_of_2(elements))
    num_tiles = triton.cdiv(elements, block)
    programs_per_expert = min(32, num_tiles)
    _reduce_gradients_kernel[(num_local_experts * programs_per_expert,)](
        grad_ptrs, grad_buffer, copies, peer_ptrs, rank, copies.shape[0], num_local_experts,
        _ELEMENT_TYPES[dtype], elements, arena_offset, num_tiles, programs_per_expert,
        triton.next_power_of_2(copies.shape[0] * num_local_experts), block,
    )
