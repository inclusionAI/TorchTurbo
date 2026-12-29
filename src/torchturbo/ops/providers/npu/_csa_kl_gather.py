"""Ascend block gather for the detached FP32 CSA KL teacher."""

import triton
import triton.language as tl


@triton.jit
def _copy_rows(src, dst, start, dest, DIM: tl.constexpr, ROWS: tl.constexpr):
    offsets = tl.arange(0, ROWS * DIM)
    data = tl.load(src + start * DIM + offsets)
    tl.store(dst + dest * DIM + offsets, data)


@triton.jit
def _gather_pair(K, KR, First, Tail, Out, OutR):
    # Each query has 512 full blocks and three individual tail tokens.
    pid = tl.program_id(0)
    row = pid // 515
    slot = pid % 515
    if slot < 512:
        start = tl.load(First + row * 512 + slot)
        dest = row * 2051 + slot * 4
        _copy_rows(K, Out, start, dest, 512, 4)
        _copy_rows(KR, OutR, start, dest, 64, 4)
    else:
        token = tl.load(Tail + row * 3 + slot - 512)
        last = row * 2051 + 2048 + slot - 512
        _copy_rows(K, Out, token, last, 512, 1)
        _copy_rows(KR, OutR, token, last, 64, 1)


def gather_pair(keys, rope, first, tail):
    """Read sanitized absolute indices, including unaligned packed segments."""
    rows = first.shape[0]
    out = keys.new_empty((rows, 2051, 512))
    out_rope = rope.new_empty((rows, 2051, 64))
    _gather_pair[(rows * 515,)](keys, rope, first, tail, out, out_rope)
    return out, out_rope
