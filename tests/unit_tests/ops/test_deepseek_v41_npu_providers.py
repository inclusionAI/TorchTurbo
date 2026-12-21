"""Exercise NPU provider discovery and the model call sites with CPU tensors."""

import importlib
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from torchturbo.models.deepseek_v41 import npu
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import SequenceParallelContext
from torchturbo.ops import OpDispatcher, OpPolicy, ops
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


@pytest.mark.parametrize("symbols", [{}, {"npu_rms_norm": None, "npu_swiglu": None}])
def test_unavailable_torch_npu_functions_use_native_only_under_auto(monkeypatch, symbols):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(**symbols))
    dispatcher = _dispatch(monkeypatch)
    for op, impl in (
        ("rms_norm", "npu_rms_norm"),
        ("grouped_rms_norm", "npu_grouped_rms_norm"),
        ("swiglu", "npu_fused_swiglu"),
    ):
        assert dispatcher.get_impl(op).op_spec().impl_name == f"torch_{op}"
        with pytest.raises(RuntimeError, match="Invalid override"):
            OpDispatcher(device_runtime=NpuRuntime(), registry=registry, overrides={op: impl})


def test_mhc_forward_and_backward(vendor, monkeypatch):
    def pre(x, phi, alpha, bias, premix, *options):
        assert options == (4, 20, 1e-6, 1e-5, True)
        return x.clone(), phi.clone(), alpha.clone(), premix.clone(), x, phi, alpha, bias

    def pre_grad(dh, dp, dr, *saved):
        assert saved[-1] == 1e-6
        return dh, dp, dr, dr, saved[-2]

    vendor.mhc_pre_sinkhorn_premix = pre
    vendor.mhc_pre_sinkhorn_premix_backward = pre_grad
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", SimpleNamespace(
        mhc_post=lambda *args: sum(args),
        mhc_post_backward=lambda dy, *args: tuple(dy * i for i in range(1, 5)),
    ))
    _dispatch(monkeypatch, "mhc_pre_sinkhorn_premix", "mhc_post")
    inputs = [torch.tensor(float(i), requires_grad=True) for i in range(5)]
    outputs = ops.mhc_pre_sinkhorn_premix(*inputs, 1e-6, 1e-5)
    loss = ops.mhc_post(*outputs)
    assert loss.item() == 7
    assert [g.item() for g in torch.autograd.grad(loss, inputs)] == [1, 2, 3, 3, 4]


def test_v1_does_not_enable_v2(vendor, monkeypatch):
    vendor.ops = SimpleNamespace(lightning_indexer=lambda *args: None)
    vendor.lightning_indexer_v2 = vendor.ops
    dispatcher = _dispatch(monkeypatch, "lightning_indexer")
    with pytest.raises(RuntimeError, match="npu_lightning_indexer_v2"):
        dispatcher.get_impl("lightning_indexer_v2")


def test_v2_requires_both_candidate_keywords(vendor, monkeypatch):
    def incomplete(q, k, w, topk, *, candidate_topk_blocks=None):
        pytest.fail("An incompatible wrapper must not run.")

    vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=incomplete)
    with pytest.raises(RuntimeError, match="npu_lightning_indexer_v2"):
        _dispatch(monkeypatch).get_impl("lightning_indexer_v2")


@pytest.mark.parametrize("wrapped", [False, True])
def test_indexer_source_consumer_and_plain_packed_offsets(vendor, monkeypatch, wrapped):
    indices = torch.zeros(4, 1, 1, dtype=torch.int32)
    pool = torch.arange(8).view(2, 4).T

    def indexer(q, k, w, topk, *, candidate_topk_blocks=None, **kwargs):
        assert q.dtype == k.dtype == torch.bfloat16 and w.dtype == torch.float32
        assert kwargs["cu_seqlens_q"].tolist() == [0, 2, 4]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 1, 2]
        if candidate_topk_blocks is None:
            assert kwargs["return_value"] == 0
            return indices, None
        assert candidate_topk_blocks == 64 and kwargs["candidate_block_size"] == 8
        return indices, None, pool, None

    def sparse(q, k, w, topk, candidates, **kwargs):
        assert candidates.is_contiguous() and torch.equal(candidates, pool)
        assert kwargs["candidate_block_size"] == 8
        return indices, None

    def forwarding_wrapper(*args, **kwargs):
        return indexer(*args, **kwargs)

    vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=forwarding_wrapper if wrapped else indexer)
    vendor.sparse_lightning_indexer = sparse
    _dispatch(monkeypatch, "lightning_indexer_v2", "sparse_lightning_indexer")
    native = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    with pytest.raises(RuntimeError, match="policy=native"):
        native.get_impl("lightning_indexer_v2")
    index = SimpleNamespace(
        sequence_parallel=SequenceParallelContext(None, 1, 0), compress_ratio=2, index_topk=1,
        candidate_source_ratio=2, candidate_topk_blocks=64, candidate_block_size=8, is_candidate_source=True,
    )
    inputs = (index, torch.ones(1, 4, 1, 2), torch.ones(1, 4, 1), torch.ones(1, 2, 2))
    packed = (torch.tensor([[1, 1, 2, 2]]), torch.tensor([[0, 1, 0, 1]]))
    picks, candidates = npu.select_indexer_blocks(*inputs, None, *packed)
    assert picks.flatten().tolist() == [-1, 0, -1, 1]
    assert torch.equal(candidates, pool)
    index.is_candidate_source = False
    for source in (candidates, None):
        selected, unused = npu.select_indexer_blocks(*inputs, source, *packed)
        assert torch.equal(selected, picks) and unused is None


def test_compressor_packed_pages_casts_and_norm(vendor, monkeypatch):
    def compressor(x, wkv, wgate, state, ape, ratio, **kwargs):
        assert x.shape == (5, 1024)
        assert x.dtype == wkv.dtype == wgate.dtype == torch.bfloat16
        assert state.dtype == ape.dtype == torch.float32 and ratio == 2
        assert kwargs["state_block_table"].tolist() == [[1], [0]]
        assert kwargs["cu_seqlens"].tolist() == [0, 3, 5]
        assert kwargs["coff"] == kwargs["cache_mode"] == 1
        return x @ (wkv + wgate).T

    def norm(x, gamma, eps):
        assert x.shape == (2, 2) and gamma.dtype == torch.float32 and eps == 1e-6
        return (x * gamma.to(x.dtype), None)

    vendor.compressor = compressor
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=norm))
    monkeypatch.delenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", raising=False)
    dispatcher = _dispatch(monkeypatch, "rms_norm")
    model = SimpleNamespace(
        compress_ratio=2, head_dim=2, wkv=torch.nn.Linear(1024, 2), wgate=torch.nn.Linear(1024, 2),
        norm=SimpleNamespace(weight=torch.ones(2, requires_grad=True), variance_epsilon=1e-6),
    )
    x = torch.ones(1, 6, 1024, dtype=torch.bfloat16, requires_grad=True)
    fused = npu.select_compressor(1024)
    assert fused.keywords["provider"] is dispatcher.get_impl("compressor")
    result = fused(model, x, torch.tensor([[1, 1, 1, 2, 2, 0]]), None)
    assert result.shape == (1, 2, 2) and result.dtype == torch.bfloat16
    result.sum().backward()
    assert x.grad[:, 5].count_nonzero() == 0
    for weight in (model.wkv.weight, model.wgate.weight, model.norm.weight):
        assert weight.grad.dtype == torch.float32


def test_kl_paired_slots_sum_and_upstream_gradient(vendor, monkeypatch):
    metadata = torch.tensor([42])

    def make_metadata(*dims, **kwargs):
        assert dims == (2, 1, 4)
        assert kwargs["batch_size"] == 1 and kwargs["topk"] == 3
        assert kwargs["max_seqlen_q"] == kwargs["max_seqlen_k"] == 2
        return metadata

    def grad(q, k, w, indices, target, **kwargs):
        assert kwargs["metadata"] is metadata and kwargs["cmp_ratio"] == 1
        assert indices.tolist() == [[[1, 0, -1]], [[0, -1, -1]]]
        assert target.tolist() == [[[0.75, 0.25, 0]], [[1, 0, 0]]]
        prob = torch.tensor([[[0.5, 0.5, math.nan]], [[0.5, math.nan, math.nan]]])
        return q, k * 2, w * 3, prob

    vendor.sparse_lightning_indexer_kl_loss_grad_metadata = make_metadata
    vendor.sparse_lightning_indexer_kl_loss_grad = grad
    _dispatch(monkeypatch, "sli_kl_loss_grad_metadata", "sli_kl_loss")
    inputs = [torch.ones(shape, requires_grad=True) for shape in ((2, 2, 4), (2, 1, 4), (2, 2))]
    target = torch.tensor([[[0, 0.75, 0.25]], [[0, 1, 0]]], requires_grad=True)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    loss = npu.indexer_kl_sum(
        *inputs, torch.tensor([[[-1, 1, 0]], [[-1, 0, -1]]]), target,
        query_cu=cu, key_cu=cu, key_residual=None, ratio=1, max_query=2, max_key=2,
    )
    assert loss.item() == pytest.approx(0.75 * math.log(1.5) + 0.25 * math.log(0.5) + math.log(2))
    (loss * 0.25).backward()
    assert target.grad is None
    for i, tensor in enumerate(inputs, 1):
        torch.testing.assert_close(tensor.grad, tensor.detach() * (i * 0.25), rtol=0, atol=0)
