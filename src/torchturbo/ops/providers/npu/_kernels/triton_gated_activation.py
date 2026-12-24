# Copyright (c) 2026, Ant Group. All rights reserved.

"""Fused Triton fwd/bwd kernels for the ``gated_activation`` provider.

One fp32 kernel replaces the elementwise chain (clamps, silu, product, cast)
for both clamp modes and any positive limit:

* a fixed-size grid of programs loops over ``[BLOCK_R, BLOCK]`` row-tiles
  (~2048 elements per fp32 operand to fit the uniform buffer); a large grid
  with one program per row is dominated by per-program overhead;
* ``BLOCK`` is the largest power of two dividing ``half``, keeping column
  chunks full-width and unmasked; odd ``half`` falls back to one masked chunk;
* ``rows`` only enters the launch config, never the compile key, so per-step
  token-count fluctuation does not recompile;
* column math stays int32; row bases widen to int64 for the address multiply.

Forward is bit-exact vs the fp32 reference for bf16 everywhere and for fp16
when ``half % 16 == 0``; on narrower blocks the transcendental lowers to a
narrower vector path with 1 fp32-ulp rounding, so fp16 output moves at most
1 ulp. Backward is analytic and within 2 ulps of autograd.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

# Fixed grid: large enough to fill the device, small enough that per-program
# overhead is hidden by the in-program row loop.
_NUM_PROGRAMS = 128

# Tile volume budget per fp32 operand; larger tiles overflow the 192KB UB.
_TILE_ELEMENTS = 2048
_MAX_BLOCK = 2048


@triton.jit
def _silu(value):
    # x / (1 + exp(-x)) is bit-exact with torch F.silu for finite inputs.
    return value / (1.0 + tl.exp(-value))


@triton.jit(do_not_specialize=["limit", "ROWS"])
def _gated_activation_fwd_kernel(
    x, out, limit, ROWS,
    HALF: tl.constexpr, BLOCK: tl.constexpr, BLOCK_R: tl.constexpr,
    CLAMP_AFTER: tl.constexpr, MASKED: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base_rows = ROWS // nprog
    extra = ROWS % nprog
    r0 = pid * base_rows + tl.minimum(pid, extra)
    r1 = r0 + base_rows + (pid < extra).to(tl.int32)
    for rt in range(r0, r1, BLOCK_R):
        rows = rt + tl.arange(0, BLOCK_R)
        rmask = rows < r1
        # Keep masked-row addresses in range so tail rows never over-read.
        srows = tl.where(rmask, rows, r1 - 1)
        rowptr = srows.to(tl.int64)[:, None] * (2 * HALF)
        optr = srows.to(tl.int64)[:, None] * HALF
        for c0 in tl.static_range(0, HALF, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)[None, :]
            if MASKED:
                # Odd HALF: the last chunk over-reads past the row end; mask it.
                m2 = rmask[:, None] & (cols < HALF)
                gate = tl.load(x + rowptr + cols, m2, other=0.0).to(tl.float32)
                up = tl.load(x + rowptr + HALF + cols, m2, other=0.0).to(tl.float32)
            else:
                m2 = rmask[:, None]
                gate = tl.load(x + rowptr + cols).to(tl.float32)
                up = tl.load(x + rowptr + HALF + cols).to(tl.float32)
            # tl.where (compare+select) lowers ~4x faster than tl.minimum here.
            up = tl.where(up > limit, limit, tl.where(up < -limit, -limit, up))
            if CLAMP_AFTER:
                silu = _silu(gate)
                act = tl.where(silu > limit, limit, silu)
            else:
                act = _silu(tl.where(gate > limit, limit, gate))
            res = (act * up).to(out.dtype.element_ty)
            tl.store(out + optr + cols, res, m2)


@triton.jit(do_not_specialize=["limit", "ROWS"])
def _gated_activation_bwd_kernel(
    x, dy, dx, limit, ROWS,
    HALF: tl.constexpr, BLOCK: tl.constexpr, BLOCK_R: tl.constexpr,
    CLAMP_AFTER: tl.constexpr, MASKED: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base_rows = ROWS // nprog
    extra = ROWS % nprog
    r0 = pid * base_rows + tl.minimum(pid, extra)
    r1 = r0 + base_rows + (pid < extra).to(tl.int32)
    for rt in range(r0, r1, BLOCK_R):
        rows = rt + tl.arange(0, BLOCK_R)
        rmask = rows < r1
        srows = tl.where(rmask, rows, r1 - 1)
        rowptr = srows.to(tl.int64)[:, None] * (2 * HALF)
        optr = srows.to(tl.int64)[:, None] * HALF
        for c0 in tl.static_range(0, HALF, BLOCK):
            cols = c0 + tl.arange(0, BLOCK)[None, :]
            if MASKED:
                m2 = rmask[:, None] & (cols < HALF)
                gate = tl.load(x + rowptr + cols, m2, other=0.0).to(tl.float32)
                up = tl.load(x + rowptr + HALF + cols, m2, other=0.0).to(tl.float32)
                gout = tl.load(dy + optr + cols, m2, other=0.0).to(tl.float32)
            else:
                m2 = rmask[:, None]
                gate = tl.load(x + rowptr + cols).to(tl.float32)
                up = tl.load(x + rowptr + HALF + cols).to(tl.float32)
                gout = tl.load(dy + optr + cols).to(tl.float32)
            up_clamped = tl.where(up > limit, limit, tl.where(up < -limit, -limit, up))
            sigmoid = tl.sigmoid(gate)
            silu = sigmoid * gate
            if CLAMP_AFTER:
                act = tl.where(silu > limit, limit, silu)
            else:
                act = _silu(tl.where(gate > limit, limit, gate))
            # torch clamp backward keeps the boundary values (inclusive bounds).
            grad_up = tl.where(
                (up >= -limit) & (up <= limit), gout * act, 0.0,
            )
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
            tl.store(dx + rowptr + cols, grad_gate.to(dx.dtype.element_ty), m2)
            tl.store(dx + rowptr + HALF + cols, grad_up.to(dx.dtype.element_ty), m2)


def _block_geom(half: int) -> tuple[int, int, bool]:
    """``(BLOCK, BLOCK_R, masked)``: largest pot dividing ``half`` (or one
    masked next-pot chunk for odd ``half``), filling the tile budget."""
    block = 1 << min(half.bit_length() - 1, 11)
    while block > 1 and half % block:
        block >>= 1
    masked = False
    if block == 1 and half > 1:
        block = min(triton.next_power_of_2(half), _MAX_BLOCK)
        masked = True
    block_r = max(1, min(_NUM_PROGRAMS, _TILE_ELEMENTS // block))
    return block, block_r, masked


def _geom(x: torch.Tensor) -> tuple[int, int, int, int, bool]:
    rows = x.numel() // x.shape[-1]
    half = x.shape[-1] // 2
    block, block_r, masked = _block_geom(half)
    return rows, half, block, block_r, masked


class _TritonGatedActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, limit: float, clamp_after: bool):
        rows, half, block, block_r, masked = _geom(x)
        x_flat = x.contiguous()
        out = torch.empty(x.shape[:-1] + (half,), dtype=x.dtype, device=x.device)
        if rows:
            nprog = min(_NUM_PROGRAMS, (rows + block_r - 1) // block_r)
            _gated_activation_fwd_kernel[(nprog,)](
                x_flat, out, limit, rows, half, block, block_r, clamp_after,
                masked,
            )
        ctx.save_for_backward(x_flat)
        ctx.limit = limit
        ctx.clamp_after = clamp_after
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x_flat,) = ctx.saved_tensors
        rows, half, block, block_r, masked = _geom(x_flat)
        dy_flat = dy.contiguous()
        dx = torch.empty_like(x_flat)
        if rows:
            nprog = min(_NUM_PROGRAMS, (rows + block_r - 1) // block_r)
            _gated_activation_bwd_kernel[(nprog,)](
                x_flat, dy_flat, dx, ctx.limit, rows, half, block, block_r,
                ctx.clamp_after, masked,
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
