"""Opt-in A3 provider comparisons with CPU FP32 references."""
import os
import sys

import pytest
import torch

from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.ops.providers.native import csa as native
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.runtime.npu import NpuRuntime

pytestmark = pytest.mark.skipif(os.getenv("TT_TEST_CSA_NPU") != "1", reason="requires Ascend A3")


@pytest.fixture
def provider():
    runtime = NpuRuntime()
    runtime.set_device(0)
    torch.manual_seed(47)
    return OpDispatcher(device_runtime=runtime, registry=registry, default_policy=OpPolicy.CUSTOM)


def _check(actual, expected):
    value = actual.detach().float().cpu()
    assert torch.isfinite(value).all()
    error = (value - expected.detach()).norm()
    assert error <= 0.02 * expected.norm() + 1e-6, (error, expected.norm())


def test_padding_only_shard(provider):
    cu = torch.tensor([0, 3, 14], dtype=torch.int32, device="npu")
    ids, counts, _ = provider.csa_indexer(
        torch.randn(8, 32, 128, device=cu.device), torch.randn(2, 128, device=cu.device),
        torch.randn(8, 32, device=cu.device), cu, query_offset=16, block_size=4, topk=512,
    )
    assert ids.shape == (8, 512)
    assert (ids == -1).all() and not counts.any()
    # Empty ranks must join KV backward without passing invalid slots to GBSA.
    tensors = [torch.randn(n, h, d, device=cu.device, requires_grad=True)
               for n, h, d in [(8, 32, 512), (8, 32, 64), (24, 1, 512), (24, 1, 64)]]
    out = provider.csa_attention(
        torch.cat(tensors[:2], -1), torch.cat(tensors[2:], -1),
        ids, counts, cu, query_offset=16, block_size=4, softmax_scale=1 / 24, value_dim=512,
    )
    out.sum().backward()
    assert not out.count_nonzero()
    for tensor in tensors:
        assert tensor.grad is not None and not tensor.grad.count_nonzero()


@pytest.mark.parametrize("heads", [16, 32])
def test_indexer_selection(provider, heads):
    q = torch.ones(16, heads, 128, dtype=torch.bfloat16)
    k = torch.zeros(516, 128, dtype=torch.bfloat16)
    k[:, 0] = torch.arange(516) // 4
    k[:, 1] = torch.arange(516) % 4 * 0.25
    w = torch.ones(16, heads)
    cu = torch.tensor([0, 2064], dtype=torch.int32)
    opts = {"query_offset": 2048, "block_size": 4, "topk": 512}
    ref, counts, _ = native.TorchCsaIndexer()(q, k, w, cu, **opts)
    selected, actual_counts, _ = provider.csa_indexer(q.npu(), k.npu(), w.npu(), cu.npu(), **opts)
    torch.testing.assert_close(selected.cpu(), ref)
    torch.testing.assert_close(actual_counts.cpu(), counts)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("lengths,prefix", [((13, 7), 0), ((9,), 2048), ((2048, 7), 2048)])
def test_gbsa(provider, lengths, prefix, heads):
    assert provider.get_impl("generic_block_sparse_attention").op_spec().impl_name == (
        "npu_generic_block_sparse_attention"
    )
    cpu = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    nq = sum(lengths)
    kv_lengths = (lengths[0] + prefix, *lengths[1:])
    q = torch.randn(nq, heads, 576, dtype=torch.bfloat16)
    k = torch.randn(nq + prefix, 1, 576, dtype=torch.bfloat16)
    complete = torch.cat(
        [
            torch.arange(nk - length + 1, nk + 1) // 4
            for length, nk in zip(lengths, kv_lengths, strict=True)
        ]
    ).int()
    counts = complete.clamp_max(512)
    # Retain a gap in long prefixes to exercise sparse gathering past block 511.
    slots = torch.arange(512, dtype=torch.int32).expand(nq, -1)
    ids = slots + (slots >= 256).int() * (complete - counts)[:, None]
    ids = ids.masked_fill(slots >= counts[:, None], -1)
    # Compare a suffix of each segment with right-aligned CPU attention.
    count = min(7, min(lengths))
    rows = torch.cat([torch.arange(end - count, end) for end in torch.tensor(lengths).cumsum(0)])
    qr = q[rows].float().requires_grad_()
    kr = k.float().requires_grad_()
    options = {"value_dim": 512, "block_size": 4, "softmax_scale": 1 / 24}
    ref = cpu.generic_block_sparse_attention(
        qr, kr, ids[rows], counts[rows], 1 / 24, lengths_q=(count,) * len(lengths),
        lengths_kv=kv_lengths, block_size=4, value_dim=512,
    )
    dy = torch.randn_like(ref, dtype=torch.bfloat16)
    ref.backward(dy.float())
    qn, kn = q.npu().requires_grad_(), k.npu().requires_grad_()
    cu = torch.tensor([0, *kv_lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    result = provider.csa_attention(
        qn, kn, ids.npu(), counts.npu(), cu.npu(), query_offset=prefix, **options,
    )
    grad = torch.zeros(nq, heads, 512, dtype=q.dtype)
    grad[rows] = dy
    result.backward(grad.npu())
    _check(result.cpu()[rows], ref)
    _check(qn.grad.cpu()[rows], qr.grad)
    _check(kn.grad, kr.grad)


@pytest.mark.parametrize("heads", [16, 32])
@pytest.mark.parametrize("empty", [False, True])
def test_indexer_kl(provider, empty, heads):
    rows, keys = (3, 1) if empty else (16, 516)
    inputs = [torch.randn(rows, heads, 128, dtype=torch.bfloat16),
              torch.randn(keys, 128, dtype=torch.bfloat16), torch.randn(rows, heads) * 0.01]
    ids = torch.arange(512, dtype=torch.int32).expand(rows, -1).clone()
    teacher = torch.rand(rows, 512)
    teacher /= teacher.sum(-1, keepdim=True)
    if empty:
        ids.fill_(-1)
        teacher.zero_()

    def evaluate(op, device):
        args = [x.to(device).detach().requires_grad_() for x in inputs]
        target = teacher.to(device).detach().requires_grad_()
        cu = torch.tensor([0, keys * 4], dtype=torch.int32, device=device)
        loss = op(*args, ids.to(device), target, cu, query_offset=keys * 4 - rows, block_size=4)
        loss.backward()
        assert target.grad is None
        return loss, *(x.grad.float().cpu() for x in args)

    expected = evaluate(native.TorchCsaIndexerKlLoss(), "cpu")
    actual = evaluate(provider.csa_indexer_kl_loss, "npu")
    for got, want in zip(actual, expected, strict=True):
        _check(got, want)


@pytest.mark.parametrize("heads,disable_fusion", [(32, False), (32, True), (64, False)])
@pytest.mark.parametrize("keys,rows", [(8191, 5), (8192, 257), (8193, 7), (12293, 5)])
def test_kl_teacher(provider, monkeypatch, heads, disable_fusion, keys, rows):
    if disable_fusion:
        monkeypatch.setitem(sys.modules, "torchturbo.ops.providers.npu._kernels._csa_kl_target", None)
    shapes = [(rows, heads, 512), (rows, heads, 64), (keys, 1, 512), (keys, 1, 64)]
    inputs = [torch.randn(shape, dtype=torch.bfloat16).float() for shape in shapes]
    starts = torch.arange(1, keys - 3, 4)
    ids = torch.arange(512).expand(rows, -1).clone()
    if keys > 8192:
        ids += 512
    if keys > 10000:
        ids[:, 0] = 0
        ids[:, -1] = starts.numel() - 2
    q, qr, k, kr = inputs
    inputs = [torch.cat((q, qr), -1), torch.cat((k, kr), -1), ids, torch.tensor([0, 1, keys])]
    kwargs = {"query_offset": keys - rows, "block_size": 4, "value_dim": 512, "softmax_scale": 1 / 24}
    expected = native.TorchCsaKlTarget()(*inputs, **kwargs)
    actual = provider.csa_kl_target(*(x.npu() for x in inputs), **kwargs)
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-6, rtol=1e-4)
