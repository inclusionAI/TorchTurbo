# Copyright (c) 2026, Ant Group. All rights reserved.

"""Precision of the Triton ``gated_activation`` provider vs the native torch one.

Random shapes/values across bf16/fp16, power-of-two and non-power-of-two
limits, and both clamp modes (forward bit-exact, backward <=2 ulp), plus
MoonEP token-count fluctuation, 3-D inputs, default provider selection, and
the unsupported-input contract. Forward tolerance is two-tier: bit-exact when
``half % 16 == 0`` (all production FFN widths) and everywhere for bf16;
fp16 on degenerate narrow-block geometries allows 1 ulp, because width<16
vector transcendentals take a narrower rounding path that differs by 1 fp32
ulp on rare inputs (~1e-5 of elements, never >1 ulp).
"""

from __future__ import annotations

import importlib
import math
import random

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_npu")

from torchturbo.ops import get_or_create_ops
from torchturbo.ops.providers.npu.gated_activation import NpuTritonGatedActivation
from torchturbo.runtime.npu import NpuRuntime

_TRITON_IMPL = "npu_triton_gated_activation"
_TORCH_IMPL = "torch_gated_activation"

_requires_triton_kernel = pytest.mark.skipif(
    not NpuTritonGatedActivation().available(),
    reason="Triton gated_activation kernel is not importable",
)


@pytest.fixture
def ops_npu(monkeypatch):
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    return get_or_create_ops(device_runtime=NpuRuntime())


def _ulp_diff_half(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max ulp distance for two half-precision tensors (sign-magnitude layout)."""
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)

    def ordered(i: torch.Tensor) -> torch.Tensor:
        magnitude = i & 0x7FFF
        return torch.where(i < 0, 0x8000 - magnitude, 0x8000 + magnitude)

    return (ordered(ia) - ordered(ib)).abs().max().item()


def _shape_pool() -> list[tuple[int, int]]:
    """Edge (rows, half) shapes plus seeded draws covering all column geometries."""
    edges = [
        (1, 1), (1, 8), (3, 48), (7, 100), (127, 768), (128, 1536),
        (129, 768), (257, 193), (1000, 2048), (4096, 512), (8192, 768),
        (16384, 1536), (65536, 768),
    ]
    rng = random.Random(20261224)
    half_pool = [1, 8, 48, 100, 193, 385, 768, 1024, 1536, 2048, 3072]
    sampled = []
    for _ in range(16):
        half = rng.choice(half_pool)
        rows = rng.randint(1, max(2, min(70000, 40_000_000 // (2 * half))))
        sampled.append((rows, half))
    return edges + sampled


def _make_input(
    rows: int,
    half: int,
    limit: float,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    """Half-precision input mixing near-limit bulk, overshoots, exact boundaries."""
    gen = torch.Generator(device="npu").manual_seed(seed)
    bulk = torch.randn(rows, 2 * half, device="npu", generator=gen, dtype=torch.float32)
    x = bulk * (0.9 * limit)
    tail = torch.randn(rows, 2 * half, device="npu", generator=gen, dtype=torch.float32)
    tail = tail * (6.0 * limit)
    pick = torch.rand(rows, 2 * half, device="npu", generator=gen) < 0.08
    x = torch.where(pick, tail, x)
    boundaries = torch.tensor(
        [
            limit, -limit,
            math.nextafter(limit, math.inf), math.nextafter(limit, 0.0),
            math.nextafter(-limit, 0.0), 0.0, 10.0 * limit, -10.0 * limit,
        ],
        device="npu",
        dtype=torch.float32,
    )
    n = min(boundaries.numel(), rows, 2 * half)
    x[:n, :n] = boundaries[:n].unsqueeze(1).expand(n, n)
    return x.to(dtype)


def _make_grad(shape: torch.Size, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="npu").manual_seed(seed)
    return torch.randn(*shape, device="npu", generator=gen, dtype=torch.float32).to(dtype)


def _run_pair(ops, x_ref, x_tri, limit, clamp_after, dy_seed):
    kwargs = dict(
        activation_func=F.silu,
        limit=limit,
        clamp_gate_after_activation=clamp_after,
    )
    ref = ops.gated_activation(x_ref, impl=_TORCH_IMPL, **kwargs)
    out = ops.gated_activation(x_tri, impl=_TRITON_IMPL, **kwargs)
    dy = _make_grad(out.shape, out.dtype, dy_seed)
    out.backward(dy)
    ref.backward(dy.clone())
    return ref, out


@_requires_triton_kernel
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("limit", [1.5, 4.0, 4.5, 5.0, 7.0])
@pytest.mark.parametrize("clamp_after", [False, True], ids=["preclamp", "postclamp"])
def test_forward_backward_match_torch_reference(ops_npu, dtype, limit, clamp_after):
    failures = []
    for index, (rows, half) in enumerate(_shape_pool()):
        seed = 4096 * index + int(limit * 2) + int(clamp_after)
        x = _make_input(rows, half, limit, dtype, seed)
        x_ref = x.clone().requires_grad_()
        x_tri = x.clone().requires_grad_()
        tag = f"({rows}, {2 * half}) {str(dtype).split('.')[-1]} limit={limit} clamp_after={clamp_after}"
        ref, out = _run_pair(ops_npu, x_ref, x_tri, limit, clamp_after, seed + 1)
        # Two-tier contract: bit-exact on wide blocks, else 1 bf16/0 or 1 fp16 ulp.
        if half % 16 == 0:
            if not torch.equal(out, ref):
                diff = (out.float() - ref.float()).abs().max().item()
                failures.append(f"{tag}: forward not bit-exact (max_abs_diff={diff})")
                continue
        else:
            fwd_ulps = _ulp_diff_half(out, ref)
            if dtype == torch.bfloat16:
                if fwd_ulps != 0:
                    failures.append(f"{tag}: bf16 forward max_ulp={fwd_ulps} (expected 0)")
                    continue
            elif fwd_ulps > 1:
                failures.append(f"{tag}: fp16 forward max_ulp={fwd_ulps} (expected <= 1)")
                continue
        ulps = _ulp_diff_half(x_tri.grad, x_ref.grad)
        if ulps > 2:
            mismatched = (x_tri.grad != x_ref.grad).sum().item()
            failures.append(
                f"{tag}: backward max_ulp={ulps} (mismatched {mismatched}/{x_tri.grad.numel()})"
            )
    assert not failures, "\n".join(failures)


@_requires_triton_kernel
@pytest.mark.parametrize("clamp_after", [False, True], ids=["preclamp", "postclamp"])
def test_token_count_fluctuation_stays_bit_exact(ops_npu, clamp_after):
    """Fluctuating token counts at fixed width stay bit-exact fwd / <=2 ulp bwd."""
    rng = random.Random(7)
    half, limit, dtype = 768, 7.0, torch.bfloat16
    for step in range(24):
        rows = rng.choice([1, 17, 256, 4081, 33333, 65536]) + rng.randint(0, 128)
        seed = 9000 + step
        x = _make_input(rows, half, limit, dtype, seed)
        x_ref = x.clone().requires_grad_()
        x_tri = x.clone().requires_grad_()
        ref, out = _run_pair(ops_npu, x_ref, x_tri, limit, clamp_after, seed + 1)
        assert torch.equal(out, ref), f"step {step}: forward diverged at rows={rows}"
        ulps = _ulp_diff_half(x_tri.grad, x_ref.grad)
        assert ulps <= 2, f"step {step}: backward max_ulp={ulps} at rows={rows}"


@_requires_triton_kernel
def test_forward_backward_match_on_3d_input(ops_npu):
    """Sequence x batch x hidden inputs keep the same semantics as 2-D rows."""
    limit, dtype, clamp_after = 7.0, torch.bfloat16, False
    x = _make_input(20, 768, limit, dtype, seed=31)
    x = x.view(5, 4, -1).contiguous()
    x_ref = x.clone().requires_grad_()
    x_tri = x.clone().requires_grad_()
    ref, out = _run_pair(ops_npu, x_ref, x_tri, limit, clamp_after, 32)
    assert out.shape == (5, 4, 768)
    assert torch.equal(out, ref)
    assert _ulp_diff_half(x_tri.grad, x_ref.grad) <= 2


@_requires_triton_kernel
def test_triton_provider_is_default_on_npu(ops_npu):
    impl = ops_npu.get_impl("gated_activation")
    assert type(impl) is NpuTritonGatedActivation


@_requires_triton_kernel
@pytest.mark.parametrize(
    "limit,activation_func,dtype,last_dim,size,match",
    [
        (0.0, F.silu, torch.bfloat16, 16, (4, 16), "limit must be positive"),
        (-2.0, F.silu, torch.bfloat16, 16, (4, 16), "limit must be positive"),
        (7.0, F.gelu, torch.bfloat16, 16, (4, 16), "activation_func must be F.silu"),
        (7.0, F.silu, torch.float32, 16, (4, 16), "dtype must be bfloat16/float16"),
        (7.0, F.silu, torch.bfloat16, 15, (4, 15), "last dim must be even"),
        (7.0, F.silu, torch.bfloat16, 16, (0, 16), "empty input"),
    ],
)
def test_triton_impl_rejects_unsupported_input(
    ops_npu, limit, activation_func, dtype, last_dim, size, match
):
    x = torch.randn(size, device="npu").to(dtype)
    with pytest.raises(ValueError, match=match):
        ops_npu.gated_activation(
            x,
            impl=_TRITON_IMPL,
            activation_func=activation_func,
            limit=limit,
            clamp_gate_after_activation=False,
        )
