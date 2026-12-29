"""Exercise NPU provider discovery and the model call sites with CPU tensors."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from torchturbo.ops import OpDispatcher, ops
from torchturbo.ops.registry import registry
from torchturbo.runtime.npu import NpuRuntime


@pytest.fixture
def vendor(monkeypatch):
    module = ModuleType("cann_ops_transformer")
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", module)
    return module


def _dispatch(monkeypatch, *names):
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", dispatcher)
    for name in names:
        assert dispatcher.get_impl(name).op_spec().impl_name == f"npu_{name}"
    return dispatcher


@pytest.mark.parametrize("cann_source", [True, False])
def test_public_indexer_pool_crosses_providers(vendor, monkeypatch, cann_source):
    # Each packed sample numbers its own compressed key blocks from zero.
    pool = torch.full((2, 1, 64), -1, dtype=torch.int32)
    pool[0, 0, :2] = torch.tensor([0, 1])
    pool[1, 0, 0] = 0
    expected = torch.tensor([[[0, 1, 2, 3]], [[0, 1, -1, -1]]], dtype=torch.int32)

    def source(q, k, w, topk, **kwargs):
        assert kwargs["candidate_topk_blocks"] == 64
        return expected, None, pool.flip(-1), None

    def consumer(q, k, w, topk, candidates, **kwargs):
        torch.testing.assert_close(candidates.sort().values, pool.sort().values)
        return expected, None

    if cann_source:
        vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=source)
    else:
        vendor.sparse_lightning_indexer = consumer
    _dispatch(monkeypatch, "lightning_indexer_v2" if cann_source else "sparse_lightning_indexer")
    query = torch.ones(2, 1, 128, dtype=torch.bfloat16)
    key = torch.zeros(6, 1, 128, dtype=torch.bfloat16)
    key[:, 0, 0] = torch.tensor([4, 3, 2, 1, 3, 2])
    weights = torch.ones(2, 1)
    options = dict(
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 4, 6], dtype=torch.int32),
        cmp_residual_k=None, cmp_ratio=1, candidate_block_size=2,
    )
    _, candidates = ops.lightning_indexer_v2(query, key, weights, 4, candidate_topk_blocks=64, **options)
    torch.testing.assert_close(candidates.sort().values, pool.sort().values)
    selected = ops.sparse_lightning_indexer(query, key, weights, 4, candidates, **options)
    torch.testing.assert_close(selected, expected)


@pytest.mark.parametrize("ratio, length", [(1, 2), (2, 4)])
def test_kl_retains_small_probabilities_and_recovers_underflow(vendor, monkeypatch, ratio, length):
    # The second sample starts with two visible keys. Key 2 has the highest
    # score but is still in the future when the probability of key 1 underflows.
    query = torch.ones(length + 1, 1, 1, dtype=torch.bfloat16, requires_grad=True)
    key = torch.tensor([81, 1, 121, 1, 241], dtype=torch.bfloat16).view(5, 1, 1).requires_grad_()
    weights = torch.ones(length + 1, 1, requires_grad=True)
    indices = torch.tensor([0, -1, 1], dtype=torch.int32).repeat(length + 1, 1, 1)
    indices[1, 0, 1] = 2
    target = torch.zeros_like(indices, dtype=torch.float32)
    target[0, 0, 2] = 1
    target[1, 0, 1:] = torch.tensor([0.25, 0.5])
    options = {
        "cu_seqlens_q": torch.tensor([0, 1, length + 1], dtype=torch.int32),
        "cu_seqlens_k": torch.tensor([0, 2, 5], dtype=torch.int32),
        "cmp_residual_k": torch.tensor([0, 1], dtype=torch.int32) if ratio == 2 else None,
        "cmp_ratio": ratio, "max_seqlen_q": length, "max_seqlen_k": 3,
    }

    def grad(q, k, w, slots, probabilities, **kwargs):
        assert slots[1, 0].tolist() == [0, 1, -1]
        assert probabilities[1, 0].tolist() == [0, 0.5, 0]
        predicted = torch.zeros_like(probabilities)
        predicted[:, 0, 0] = 1
        predicted[:2, 0, 1] = torch.tensor([-80., -120.]).exp()
        return q, k, w, predicted

    vendor.sparse_lightning_indexer_kl_loss_grad_metadata = lambda *args, **kwargs: None
    vendor.sparse_lightning_indexer_kl_loss_grad = grad
    _dispatch(monkeypatch, "sli_kl_loss")
    inputs = query, key, weights, indices, target
    expected = ops.sli_kl_loss(*inputs, impl="torch_sli_kl_loss", **options)
    actual = ops.sli_kl_loss(*inputs, **options)
    torch.testing.assert_close(actual, expected)
    assert actual.item() == pytest.approx(140.0)
    for tensor, gradient in zip(inputs[:3], torch.autograd.grad(actual, inputs[:3]), strict=True):
        torch.testing.assert_close(gradient, tensor)


def test_mhc_forward_and_backward(vendor, monkeypatch):
    def pre(x, phi, alpha, bias, premix, *options):
        assert options == (4, 20, 1e-6, 1e-5, True)
        comb = premix.new_ones(1, 2, 16)
        return x.sum(2), premix.clone(), comb, premix.clone(), x, phi, alpha, bias

    def pre_grad(dh, dp, dr, *saved):
        assert saved[-1] == 1e-6
        assert (dh == 3).all() and (dp == 4).all() and (dr == 2).all()
        return tuple(torch.full_like(t, i) for i, t in enumerate((*saved[:4], saved[-2]), 1))

    vendor.mhc_pre_sinkhorn_premix = pre
    vendor.mhc_pre_sinkhorn_premix_backward = pre_grad
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", SimpleNamespace(
        mhc_post=lambda residual, comb, x, post: residual + x.unsqueeze(2),
        mhc_post_backward=lambda dy, *args: tuple(torch.full_like(t, i) for i, t in enumerate(args, 1)),
    ))
    _dispatch(monkeypatch, "mhc_pre_sinkhorn_premix", "mhc_post")
    residual = torch.ones(1, 2, 4, 128, dtype=torch.bfloat16, requires_grad=True)
    params = [torch.ones(shape, requires_grad=True) for shape in ((24, 512), (3,), (24,), (1, 2, 4))]
    hidden, post, comb, _ = ops.mhc_pre_sinkhorn_premix(residual, *params, 1e-6, 1e-5)
    out = ops.mhc_post(residual, comb.unflatten(-1, (4, 4)), hidden, post)
    assert (out == 5).all()
    grads = torch.autograd.grad(out.sum(), (residual, *params))
    for grad, expected in zip(grads, (2, 2, 3, 4, 5), strict=True):
        assert (grad == expected).all()
    with pytest.raises(ValueError, match="CANN mHC"):
        ops.mhc_pre_sinkhorn_premix(residual.float(), *params, 1e-6, 1e-5)
    with pytest.raises(ValueError, match="CANN mHC"):
        ops.mhc_post(residual[:, :, :2], comb, hidden, post)


def test_v1_does_not_enable_v2(vendor, monkeypatch):
    vendor.ops = SimpleNamespace(lightning_indexer=lambda *args: None)
    vendor.lightning_indexer_v2 = vendor.ops
    dispatcher = _dispatch(monkeypatch, "lightning_indexer")
    assert dispatcher.get_impl("lightning_indexer_v2").op_spec().impl_name == "torch_lightning_indexer_v2"
    with pytest.raises(RuntimeError, match="npu_lightning_indexer_v2"):
        dispatcher.get_impl("lightning_indexer_v2", impl="npu_lightning_indexer_v2")


def test_v2_requires_both_candidate_keywords(vendor, monkeypatch):
    def incomplete(q, k, w, topk, *, candidate_topk_blocks=None):
        pytest.fail("An incompatible wrapper must not run.")

    vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=incomplete)
    dispatcher = _dispatch(monkeypatch)
    assert dispatcher.get_impl("lightning_indexer_v2").op_spec().impl_name == "torch_lightning_indexer_v2"
    with pytest.raises(RuntimeError, match="npu_lightning_indexer_v2"):
        dispatcher.get_impl("lightning_indexer_v2", impl="npu_lightning_indexer_v2")
