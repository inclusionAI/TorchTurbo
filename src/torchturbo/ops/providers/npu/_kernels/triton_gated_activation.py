# Copyright (c) 2026, Ant Group. All rights reserved.

"""Fused Triton fwd/bwd kernels for the ``gated_activation`` provider.

One fp32 kernel replaces the elementwise chain (clamps, silu, product, cast)
for both clamp modes and any positive limit:

* work is split into ``[ROWS_T, BLOCK]`` tiles and one program per core
  walks a contiguous tile range; a 4096-element tile fills the on-chip
  buffer without spilling, while one program per tile is dominated by
  per-program overhead;
* ``BLOCK`` is the largest power of two dividing ``half`` (capped at 512),
  keeping column chunks full-width and unmasked; other ``half`` values fall
  back to one masked next-power-of-two chunk, and the row extent is capped
  at 128 because padded skinny tiles would overflow the UB;
* ``rows`` and the tile schedule only enter the launch config, never the
  compile key, so per-step token-count fluctuation does not recompile;
* column math stays int32; row bases widen to int64 for the address multiply.

Forward is bit-exact vs the fp32 reference for bf16 everywhere and for fp16
when ``half % 16 == 0``; on narrower blocks the transcendental lowers to a
narrower vector path with 1 fp32-ulp rounding, so fp16 output moves at most
1 ulp. Backward is analytic and within 2 ulps of autograd.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

# Tile volume budget per fp32 operand; larger tiles overflow the 192KB UB.
_TILE_ELEMENTS = 4096
# Column-chunk cap; wider chunks shrink the row extent and lost in benchmarks.
_MAX_BLOCK = 512
# Row-extent cap: narrow column blocks get padded to 8 vector lanes and
# multi-buffered, so tall skinny tiles would overflow the UB.
_MAX_ROWS_T = 128


@lru_cache
def _num_cores(device_index: int) -> int:
    from triton.runtime import driver

    return driver.active.utils.get_device_properties(device_index)["num_vectorcore"]


@triton.jit
def _silu(value):
    # x / (1 + exp(-x)) is bit-exact with torch F.silu for finite inputs.
    return value / (1.0 + tl.exp(-value))


@triton.jit(do_not_specialize=["limit", "rows", "num_tiles", "tiles_per_program"])
def _gated_activation_fwd_kernel(
    x, out, limit, rows, num_tiles, tiles_per_program,
    HALF: tl.constexpr, BLOCK: tl.constexpr, ROWS_T: tl.constexpr,
    CLAMP_AFTER: tl.constexpr, MASKED: tl.constexpr,
):
    n_col_tiles: tl.constexpr = tl.cdiv(HALF, BLOCK)
    start = tl.program_id(0) * tiles_per_program
    end = tl.minimum(start + tiles_per_program, num_tiles)
    for tile in range(start, end):
        tile_row = tile // n_col_tiles
        row = tile_row * ROWS_T + tl.arange(0, ROWS_T)
        col = (tile - tile_row * n_col_tiles) * BLOCK + tl.arange(0, BLOCK)
        mask = (row[:, None] < rows) & (col[None, :] < HALF)
        row_base = row.to(tl.int64)[:, None]
        in_off = row_base * (2 * HALF) + col[None, :]
        out_off = row_base * HALF + col[None, :]
        gate = tl.load(x + in_off, mask, other=0.0).to(tl.float32)
        up = tl.load(x + in_off + HALF, mask, other=0.0).to(tl.float32)
        # tl.where (compare+select) lowers ~4x faster than tl.minimum here.
        up = tl.where(up > limit, limit, tl.where(up < -limit, -limit, up))
        if CLAMP_AFTER:
            silu = _silu(gate)
            act = tl.where(silu > limit, limit, silu)
        else:
            act = _silu(tl.where(gate > limit, limit, gate))
        tl.store(out + out_off, (act * up).to(out.dtype.element_ty), mask)


@triton.jit(do_not_specialize=["limit", "rows", "num_tiles", "tiles_per_program"])
def _gated_activation_bwd_kernel(
    x, dy, dx, limit, rows, num_tiles, tiles_per_program,
    HALF: tl.constexpr, BLOCK: tl.constexpr, ROWS_T: tl.constexpr,
    CLAMP_AFTER: tl.constexpr, MASKED: tl.constexpr,
):
    n_col_tiles: tl.constexpr = tl.cdiv(HALF, BLOCK)
    start = tl.program_id(0) * tiles_per_program
    end = tl.minimum(start + tiles_per_program, num_tiles)
    for tile in range(start, end):
        tile_row = tile // n_col_tiles
        row = tile_row * ROWS_T + tl.arange(0, ROWS_T)
        col = (tile - tile_row * n_col_tiles) * BLOCK + tl.arange(0, BLOCK)
        mask = (row[:, None] < rows) & (col[None, :] < HALF)
        row_base = row.to(tl.int64)[:, None]
        in_off = row_base * (2 * HALF) + col[None, :]
        out_off = row_base * HALF + col[None, :]
        gate = tl.load(x + in_off, mask, other=0.0).to(tl.float32)
        up = tl.load(x + in_off + HALF, mask, other=0.0).to(tl.float32)
        gout = tl.load(dy + out_off, mask, other=0.0).to(tl.float32)
        up_clamped = tl.where(up > limit, limit, tl.where(up < -limit, -limit, up))
        sigmoid = tl.sigmoid(gate)
        silu = sigmoid * gate
        if CLAMP_AFTER:
            act = tl.where(silu > limit, limit, silu)
        else:
            act = _silu(tl.where(gate > limit, limit, gate))
        # torch clamp backward keeps the boundary values (inclusive bounds).
        grad_up = tl.where((up >= -limit) & (up <= limit), gout * act, 0.0)
        grad_act = gout * up_clamped
        if CLAMP_AFTER:
            # silu'(g); the clamp mask uses the unclamped activation.
            silu_d = sigmoid * (1.0 + gate * (1.0 - sigmoid))
            grad_gate = tl.where(silu <= limit, grad_act * silu_d, 0.0)
        else:
            gate_c = tl.where(gate > limit, limit, gate)
            sigmoid_c = tl.sigmoid(gate_c)
            silu_d = sigmoid_c * (1.0 + gate_c * (1.0 - sigmoid_c))
            grad_gate = tl.where(gate <= limit, grad_act * silu_d, 0.0)
        tl.store(dx + in_off, grad_gate.to(dx.dtype.element_ty), mask)
        tl.store(dx + in_off + HALF, grad_up.to(dx.dtype.element_ty), mask)


def _tile_geom(half: int) -> tuple[int, int, bool]:
    """``(BLOCK, ROWS_T, masked)``: largest power of two dividing ``half``
    capped at 512, row extent filling the tile budget."""
    block = 1 << min(half.bit_length() - 1, _MAX_BLOCK.bit_length() - 1)
    while block > 1 and half % block:
        block >>= 1
    masked = False
    if block == 1 and half > 1:
        block = min(triton.next_power_of_2(half), _MAX_BLOCK)
        masked = True
    rows_t = max(1, min(_MAX_ROWS_T, _TILE_ELEMENTS // block))
    return block, rows_t, masked


def _grid(
    rows: int, rows_t: int, half: int, block: int, device: torch.device,
) -> tuple[int, int, int]:
    """``(programs, num_tiles, tiles_per_program)``: one contiguous tile range
    per core, rounded to a multiple of 4 so programs walk equal strides."""
    num_tiles = triton.cdiv(rows, rows_t) * triton.cdiv(half, block)
    num_cores = _num_cores(device.index if device.index is not None else 0)
    tiles_per_program = triton.cdiv(triton.cdiv(num_tiles, num_cores), 4) * 4
    return triton.cdiv(num_tiles, tiles_per_program), num_tiles, tiles_per_program


class _TritonGatedActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, limit: float, clamp_after: bool):
        half = x.shape[-1] // 2
        rows = x.numel() // x.shape[-1]
        block, rows_t, masked = _tile_geom(half)
        programs, num_tiles, tiles_per_program = _grid(
            rows, rows_t, half, block, x.device,
        )
        x_flat = x.contiguous()
        out = torch.empty(x.shape[:-1] + (half,), dtype=x.dtype, device=x.device)
        _gated_activation_fwd_kernel[(programs,)](
            x_flat, out, limit, rows, num_tiles, tiles_per_program, half,
            block, rows_t, clamp_after, masked,
            enable_auto_bind_sub_block=False,
        )
        ctx.save_for_backward(x_flat)
        ctx.limit = limit
        ctx.clamp_after = clamp_after
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x_flat,) = ctx.saved_tensors
        half = x_flat.shape[-1] // 2
        rows = x_flat.numel() // x_flat.shape[-1]
        block, rows_t, masked = _tile_geom(half)
        programs, num_tiles, tiles_per_program = _grid(
            rows, rows_t, half, block, x_flat.device,
        )
        dy_flat = dy.contiguous()
        dx = torch.empty_like(x_flat)
        _gated_activation_bwd_kernel[(programs,)](
            x_flat, dy_flat, dx, ctx.limit, rows, num_tiles,
            tiles_per_program, half, block, rows_t, ctx.clamp_after, masked,
            enable_auto_bind_sub_block=False,
        )
        return dx.view(*dy.shape[:-1], 2 * half), None, None


def launch_triton_gated_activation(
    x: torch.Tensor,
    *,
    activation_func: Callable[[torch.Tensor], torch.Tensor],
    limit: float = 0.0,
    clamp_gate_after_activation: bool = False,
) -> torch.Tensor:
    """Fused Triton result; unsupported input raises ``ValueError``."""
    unsupported = None
    if activation_func is not F.silu:
        unsupported = "activation_func must be F.silu"
    elif float(limit) <= 0:
        unsupported = f"limit must be positive, got {float(limit)}"
    elif x.dtype not in _SUPPORTED_DTYPES:
        unsupported = f"dtype must be bfloat16/float16, got {x.dtype}"
    elif x.shape[-1] % 2 != 0:
        unsupported = f"last dim must be even, got {x.shape[-1]}"
    elif x.numel() == 0:
        unsupported = "empty input"
    if unsupported is not None:
        raise ValueError(f"triton gated_activation does not support {unsupported}")
    return _TritonGatedActivation.apply(
        x, float(limit), bool(clamp_gate_after_activation),
    )
