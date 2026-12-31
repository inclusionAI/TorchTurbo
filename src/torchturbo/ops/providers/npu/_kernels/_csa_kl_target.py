"""Fused CSA KL teacher for Ascend 910C, 32 heads and four-token blocks."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cann.extension import insert_slice


@triton.jit
def _bounds(First, Tail, Low, High, rows):
    # Bound the union of the slots of four adjacent queries. The union only
    # controls compute tiling. Each query selects its own causal indices later.
    group = tl.program_id(0)
    idx = group * 2048 + tl.arange(0, 2048)
    starts = tl.load(First + idx, idx < rows * 512, other=-1)
    j = tl.arange(0, 16)
    offsets = group * 12 + j
    tails = tl.load(Tail + offsets, (j < 12) & (offsets < rows * 3), other=-1)
    low = tl.minimum(tl.min(tl.where(starts >= 0, starts, 2147483647), 0),
                     tl.min(tl.where(tails >= 0, tails, 2147483647), 0))
    high = tl.maximum(tl.max(starts, 0) + 3, tl.max(tails, 0))
    tl.store(Low + group, tl.where(low == 2147483647, 0, low))
    tl.store(High + group, high)


@triton.jit
def _scores(Q, QR, K, KR, S, Low, High, n_keys, n_heads, width, B: tl.constexpr, REBASE: tl.constexpr):
    # Group four query rows into a single 128-column Cube tile.
    pid = tl.program_id(0)
    # Vary the query group first so that a fixed KV tile does not always
    # map to the same Cube core when the KV grid width divides the core count.
    groups = (n_heads + 127) // 128
    group = pid % groups
    tile = pid // groups
    low = tl.load(Low + group)
    high = tl.load(High + group)
    origin = low if REBASE else 0
    begin = origin + tile * B
    if (begin <= high) & (begin + B > low):
        h = group * 128 + tl.arange(0, 128)
        k = begin + tl.arange(0, B)
        acc = tl.full((B, 128), 0.0, tl.float32)
        for i in range(8):
            d = i * 64 + tl.arange(0, 64)
            x = tl.load(Q + h[:, None] * 512 + d[None, :], h[:, None] < n_heads, other=0.)
            y = tl.load(K + k[:, None] * 512 + d[None, :], k[:, None] < n_keys, other=0.)
            acc = tl.dot(y, tl.trans(x), acc, input_precision="ieee")
        dr = tl.arange(0, 64)
        xr = tl.load(QR + h[:, None] * 64 + dr[None, :], h[:, None] < n_heads, other=0.)
        yr = tl.load(KR + k[:, None] * 64 + dr[None, :], k[:, None] < n_keys, other=0.)
        acc += tl.dot(yr, tl.trans(xr), input_precision="ieee")
        dest = S + (group * width + (k[:, None] - origin)) * 128 + tl.arange(0, 128)[None, :]
        tl.store(dest, acc)


@triton.jit
def _select(S, First, Tail, P, Low, scale, width, REBASE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // 65
    tile = pid % 65
    h = tl.arange(0, 32)
    t = tl.arange(0, 32)
    origin = tl.load(Low + row // 4) if REBASE else 0
    base = S + (row // 4 * width * 4 + row % 4) * 32
    scores = tl.full((32, 32), -float("inf"), tl.float32)
    if tile < 64:
        for i in tl.static_range(8):
            f = tl.load(First + row * 512 + tile * 8 + i)
            offset = (tl.maximum(f - origin, 0) + tl.arange(0, 4)[:, None]) * 128 + h[None, :]
            # Padding slots would otherwise repeatedly read the same four rows at offset zero.
            block = tl.load(base + offset, mask=f >= 0, other=0.)
            vals = tl.where(f >= 0, block * scale, -float("inf"))
            scores = insert_slice(scores, vals, [i * 4, 0], [4, 32], [1, 1])
    else:
        for j in tl.static_range(3):
            tid = tl.load(Tail + row * 3 + j)
            v = tl.load(base + tl.maximum(tid - origin, 0) * 128 + h, mask=tid >= 0, other=0.)
            z = tl.where(tid >= 0, v * scale, -float("inf"))
            scores = insert_slice(scores, z[None, :], [j, 0], [1, 32], [1, 1])
    tl.store(P + (row * 32 + h[:, None]) * 2080 + tile * 32 + t[None, :], tl.trans(scores))


@triton.jit
def _probs(Scores, B: tl.constexpr):
    # One vector program normalizes eight independent heads from one query.
    pid = tl.program_id(0)
    start = (pid * 8 + tl.arange(0, 8))[:, None] * (2048 + B)
    t = tl.arange(0, 2048)[None, :]
    x = tl.load(Scores + start + t)
    tail = tl.load(Scores + start + 2048 + tl.arange(0, B)[None, :])
    peak = tl.maximum(tl.max(x, 1), tl.max(tail, 1))
    # A fully masked head has zero valid mass, including the tail.
    peak = tl.where(peak == -float("inf"), 0.0, peak)
    ex = tl.exp(x - peak[:, None])
    denom = tl.sum(ex, 1) + tl.sum(tl.exp(tail - peak[:, None]), 1)
    # Preserve the previous eight-head reduction tree. Reuse its first row
    # for the sum instead of materializing all 32 probability vectors.
    probs = ex / tl.maximum(denom[:, None], 1.0)
    tl.store(Scores + pid * 8 * (2048 + B) + tl.arange(0, 2048), tl.sum(probs, 0))


@triton.jit
def _pool_and_normalize(Scores, Out, B: tl.constexpr):
    row = tl.program_id(0)
    t = tl.arange(0, 2048)
    total = tl.full((2048,), 0.0, tl.float32)
    for i in tl.static_range(4):
        total += tl.load(Scores + (row * 32 + i * 8) * (2048 + B) + t)
    # Pairwise maxima implement pooling across four adjacent tokens.
    even, odd = tl.split(tl.reshape(total, (1024, 2)))
    left, right = tl.split(tl.reshape(tl.maximum(even, odd), (512, 2)))
    pooled = tl.maximum(left, right) * 0.03125
    norm = tl.maximum(tl.sum(pooled, 0), 1.e-10)
    tl.store(Out + row * 512 + tl.arange(0, 512), pooled / norm)


@triton.jit
def _pack_sparse_scores(S, First, Tail, P, scale):
    pid = tl.program_id(0)
    row = pid // 65
    tile = pid % 65
    h = tl.arange(0, 32)
    t = tl.arange(0, 32)
    offset = tile * 32 + t
    block = tl.load(S + (row * 2051 + offset[:, None]) * 32 + h[None, :],
                    offset[:, None] < 2051, other=0.)
    if tile < 64:
        valid = tl.load(First + row * 512 + tile * 8 + tl.arange(0, 8)) >= 0
        scaled = tl.reshape(block, (8, 4, 32)) * scale
        block = tl.reshape(tl.where(valid[:, None, None], scaled, -float("inf")), (32, 32))
    else:
        valid_tail = tl.load(Tail + row * 3 + t, mask=t < 3, other=-1) >= 0
        block = tl.where(valid_tail[:, None], block * scale, -float("inf"))
    tl.store(P + (row * 32 + h[:, None]) * 2080 + offset[None, :], tl.trans(block))


def _sparse_chunk(q, qr, k, kr, first, tail, scale, scores, out):
    # Very wide spans use only the selected keys, independent of context length.
    from ._csa_kl_gather import gather_pair

    starts, tokens = first.clamp_min(0), tail.clamp_min(0)
    with torch.autocast(device_type="npu", enabled=False):
        for start in range(0, len(q), 64):
            sl = slice(start, start + 64)
            lat, rope = gather_pair(k, kr, starts[sl], tokens[sl])
            logits = torch.bmm(lat, q[sl].transpose(1, 2))
            logits += torch.bmm(rope, qr[sl].transpose(1, 2))
            del lat, rope
            _pack_sparse_scores[(len(logits) * 65,)](logits, first[sl], tail[sl], scores[start:], float(scale))
    _probs[(len(q) * 4,)](scores, 32)
    _pool_and_normalize[(len(q),)](scores, out, 32)


@lru_cache(maxsize=None)
def _vector_stream(device):
    return torch.npu.Stream(device=device)


def fused_kl_target(q, qr, k, kr, first, tail, scale):
    """Detached FP32 teacher for 32 heads, 512 blocks and 4 tokens per block.

    First and tail contain absolute row offsets, with -1 for masked slots.
    Overlap score computation with vector work on the preceding chunk. The
    final 32-token tile holds the tail, excluded from block pooling. Wide
    spans gather only the sparse keys and share the same FP32 reduction.
    """
    rows = q.shape[0]
    if rows == 0:
        return q.new_empty((0, 512))
    q, qr, k, kr, first, tail = (x.contiguous() for x in (q, qr, k, kr, first, tail))
    block = 256
    # A local score tile is indexed relative to its group's first key.
    # K still uses absolute positions, even when an SP shard starts mid-sample.
    window = 8192
    rebase = k.shape[0] > window
    chunk = min(rows, 256)
    groups = triton.cdiv(rows, 4)
    low = first.new_empty((groups,))
    high = first.new_empty((groups,))
    _bounds[(groups,)](first, tail, low, high, rows)
    scores = q.new_empty((chunk, 32, 2080))
    out = q.new_empty((rows, 512))
    starts = range(0, rows, chunk)
    width = triton.cdiv(k.shape[0], block) * block
    if rebase:
        # A single host read schedules all chunks. Four rows share a Cube
        # tile, so a boundary between packed samples can widen their span.
        spans = high - low + 1
        groups_per_chunk = triton.cdiv(chunk, 4)
        pad = (-groups) % groups_per_chunk
        if pad:
            spans = torch.nn.functional.pad(spans, (0, pad))
        spans = spans.view(-1, groups_per_chunk).amax(dim=1).tolist()
        # Process wide spans before allocating the dense buffers. This keeps
        # the gather scratch and the double-buffered scores disjoint in time.
        local = []
        width = 0
        for start, span in zip(starts, spans):
            if span > window:
                sl = slice(start, start + chunk)
                _sparse_chunk(q[sl], qr[sl], k, kr, first[sl], tail[sl], scale, scores, out[sl])
            else:
                local.append(start)
                width = max(width, triton.cdiv(span, block) * block)
        if not local:
            return out
        starts = local

    # Keep short inputs on the caller stream. For longer inputs, alternate
    # score buffers so the Cube producer can run one chunk ahead of _select.
    main = torch.npu.current_stream(q.device)
    vector = _vector_stream(q.device) if len(starts) > 2 else main
    overlap = vector != main
    slots = 2 if overlap else 1
    dense = q.new_empty((slots, triton.cdiv(chunk, 4), width, 128))
    if overlap:
        ready = torch.npu.Event()
        consumed = torch.npu.Event()
    try:
        for i, start in enumerate(starts):
            count = min(chunk, rows - start)
            grid = triton.cdiv(count, 4) * (width // block)
            buf = dense[i % slots]
            _scores[(grid,)](
                q[start:], qr[start:], k, kr, buf, low[start // 4:], high[start // 4:],
                k.shape[0], count * 32, width, block, rebase,
            )
            if overlap:
                ready.record(main)
                # Before producing i+1, wait for the last read of buffer i-1.
                if i:
                    main.wait_event(consumed)
                vector.wait_event(ready)
            with torch.npu.stream(vector):
                _select[(count * 65,)](
                    buf, first[start:], tail[start:], scores, low[start // 4:], float(scale), width, rebase,
                )
                if overlap:
                    consumed.record(vector)
                _probs[(count * 4,)](scores, 32)
                _pool_and_normalize[(count,)](scores, out[start:], 32)
    finally:
        if overlap:
            # All allocations belong to main, including scratch reused on vector.
            main.wait_stream(vector)
    return out
