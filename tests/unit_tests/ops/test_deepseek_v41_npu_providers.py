"""Exercise NPU provider discovery and the model call sites with CPU tensors."""

import importlib
import math
import sys
from dataclasses import replace
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch

from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy
from torchturbo.models.deepseek_v41 import attention, npu
from torchturbo.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41TextConfig
from torchturbo.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41RMSNorm
from torchturbo.models.deepseek_v41.packed_metadata import PackedAttentionMetadata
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


def test_cann_mla_layout_checked_before_forward(vendor, monkeypatch):
    for suffix in ("", "_metadata", "_grad", "_grad_metadata"):
        setattr(vendor, "sparse_flash_mla" + suffix, torch.add)
    monkeypatch.setattr(npu, "get_device_runtime", NpuRuntime)
    _dispatch(monkeypatch, "sparse_flash_mla")
    text = DeepseekV41TextConfig(head_dim=128)
    with pytest.raises(ValueError, match="BF16"):
        npu.validate_training(text, EngineConfig(mixed_precision=MixedPrecisionPolicy.FP32), 1)
    with pytest.raises(ValueError, match="head_dim=512"):
        npu.validate_training(text, EngineConfig(), 1)


@pytest.mark.parametrize("source,consumer", [(True, False), (False, True), (True, True)])
def test_cann_pool_contract_only_for_active_consumers(vendor, monkeypatch, source, consumer):
    if source:
        vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=lambda *a, **kw: None)
    if consumer:
        vendor.sparse_lightning_indexer = torch.add
    monkeypatch.setattr(npu, "get_device_runtime", NpuRuntime)
    _dispatch(monkeypatch)
    text = DeepseekV41TextConfig(
        num_hidden_layers=2, compress_ratios=[2, 2], kv_source_layer_ids=[0], index_source_layer_ids=[0],
        index_head_dim=128, index_topk=512, candidate_source_layer_id=0, candidate_topk_blocks=64,
    )
    npu.validate_training(text, EngineConfig(), 1)
    if not source:
        # A CANN consumer that no layer calls imposes no restrictions on Native.
        text.candidate_topk_blocks = 16
        npu.validate_training(text, EngineConfig(), 1)
        text.candidate_topk_blocks = 64
    text.index_source_layer_ids = [0, 1]
    npu.validate_training(text, EngineConfig(), 1)
    for field, value in (("index_topk", 4096), ("candidate_topk_blocks", 16), ("candidate_block_size", 3)):
        original = getattr(text, field)
        setattr(text, field, value)
        with pytest.raises(ValueError, match=field):
            npu.validate_training(text, EngineConfig(), 1)
        setattr(text, field, original)


@pytest.mark.parametrize("wrapped", [False, True])
def test_indexer_source_consumer_and_plain_packed_offsets(vendor, monkeypatch, wrapped):
    indices = torch.zeros(4, 1, 1, dtype=torch.int32)
    pool = torch.full((64, 4, 1), -1, dtype=torch.int32).permute(1, 2, 0)
    pool[1::2, 0, -1] = 0

    def check_layout(kwargs):
        assert kwargs["cu_seqlens_q"].tolist() == [0, 2, 4]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 1, 2]
        assert kwargs["cmp_residual_k"].tolist() == [0, 0] and kwargs["cmp_ratio"] == 2
        assert kwargs["layout_q"] == kwargs["layout_k"] == "TND"
        assert kwargs["mask_mode"] == 3 and kwargs["max_seqlen_q"] == -1

    def indexer(q, k, w, topk, *, candidate_topk_blocks=None, **kwargs):
        assert q.dtype == k.dtype == torch.bfloat16 and w.dtype == torch.float32
        assert [t.data_ptr() for t in (q, w, k)] == [t.data_ptr() for t in inputs[1:]]
        check_layout(kwargs)
        if candidate_topk_blocks is None:
            assert kwargs["return_value"] == 0
            return indices, None
        assert candidate_topk_blocks == 64 and kwargs["candidate_block_size"] == 8
        return indices, None, pool, None

    def sparse(q, k, w, topk, candidates, **kwargs):
        check_layout(kwargs)
        assert candidates.is_contiguous() and torch.equal(candidates, pool)
        assert kwargs["candidate_block_size"] == 8
        return indices, None

    def forwarding_wrapper(*args, **kwargs):
        return indexer(*args, **kwargs)

    vendor.lightning_indexer_v2 = SimpleNamespace(lightning_indexer=forwarding_wrapper if wrapped else indexer)
    vendor.sparse_lightning_indexer = sparse
    _dispatch(monkeypatch, "lightning_indexer_v2", "sparse_lightning_indexer")
    native = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    assert native.get_impl("lightning_indexer_v2").op_spec().impl_name == "torch_lightning_indexer_v2"
    index = SimpleNamespace(
        compress_ratio=2, index_topk=1,
        candidate_source_ratio=2, candidate_topk_blocks=64, candidate_block_size=8, is_candidate_source=True,
    )
    inputs = (index, torch.ones(1, 4, 1, 2, dtype=torch.bfloat16), torch.ones(1, 4, 1),
              torch.ones(1, 2, 2, dtype=torch.bfloat16))
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 2, 4], dtype=torch.int32), 4)
    picks, candidates = attention.select_indexer_blocks(*inputs, None, metadata)
    assert picks.dtype == torch.int32
    assert picks.flatten().tolist() == [-1, 0, -1, 1]
    assert torch.equal(candidates, pool)
    index.is_candidate_source = False
    for source in (candidates, None):
        selected, unused = attention.select_indexer_blocks(*inputs, source, metadata)
        assert torch.equal(selected, picks) and unused is None


def test_sharded_indexer_uses_local_queries_and_visible_key_prefixes(monkeypatch):
    def score(q, k, w, topk, **kwargs):
        assert q.flatten().tolist() == w.flatten().tolist() == [4, 6, 7]
        assert k.flatten().tolist() == [0, 1, 2]
        assert kwargs["cu_seqlens_q"].tolist() == [0, 1, 3]
        assert kwargs["cu_seqlens_k"].tolist() == [0, 2, 3]
        assert kwargs["cmp_residual_k"].tolist() == [1, 0]
        return torch.tensor([[[1]], [[0]], [[0]]], dtype=torch.int32), None

    monkeypatch.setattr(attention, "ops", SimpleNamespace(lightning_indexer_v2=score))
    index = SimpleNamespace(
        compress_ratio=2, index_topk=1,
        candidate_block_size=8, is_candidate_source=False,
    )
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 5, 6, 11], dtype=torch.int32), 12)
    metadata = replace(metadata, query_start=4)
    q, k = torch.arange(4, 8).view(1, 4, 1, 1), torch.arange(4).view(1, 4, 1)
    picks, _ = attention.select_indexer_blocks(index, q, q.squeeze(-1), k, None, metadata)
    assert picks.dtype == torch.int32
    assert picks.flatten().tolist() == [1, -1, -1, 2]


def test_compressor_override_selects_native_with_cann_available(vendor):
    vendor.compressor = torch.add
    dispatcher = OpDispatcher(
        device_runtime=NpuRuntime(), registry=registry, overrides={"csa2_compressor": "torch_csa2_compressor"},
    )
    assert dispatcher.get_impl("csa2_compressor").op_spec().impl_name == "torch_csa2_compressor"
    x = torch.ones(1, 2, 8, dtype=torch.bfloat16)
    weight = torch.ones(4, 8)
    args = x, weight, weight, torch.tensor([0, 2], dtype=torch.int32), 1, 4
    assert (dispatcher.csa2_compressor(*args) == 8).all()
    with pytest.raises(ValueError, match="CANN CSA2 compressor"):
        dispatcher.csa2_compressor(*args, impl="cann_compressor")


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
        assert x.shape == (2, 512) and x.dtype == gamma.dtype == torch.float32 and eps == 1e-6
        return (x * gamma, None)

    vendor.compressor = compressor
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=norm))
    dispatcher = _dispatch(monkeypatch, "rms_norm")
    model = SimpleNamespace(
        compress_ratio=2, head_dim=512, wkv=torch.nn.Linear(1024, 512), wgate=torch.nn.Linear(1024, 512),
        norm=DeepseekV41RMSNorm(512, eps=1e-6),
    )
    model.norm.forward = MethodType(npu._rms_norm, model.norm)
    x = torch.ones(1, 6, 1024, dtype=torch.bfloat16, requires_grad=True)
    assert dispatcher.get_impl("csa2_compressor").op_spec().impl_name == "cann_compressor"
    metadata = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 3, 5], dtype=torch.int32), 6)
    result = attention.compress_csa2(model, x, metadata)
    assert result.shape == (1, 2, 512) and result.dtype == torch.bfloat16
    result.sum().backward()
    assert x.grad[:, 5].count_nonzero() == 0
    for weight in (model.wkv.weight, model.wgate.weight, model.norm.weight):
        assert weight.grad.dtype == torch.float32


def test_kl_paired_slots_sum_and_upstream_gradient(vendor, monkeypatch):
    from torchturbo.ops.providers.npu import sparse_lightning_indexer_kl_loss_grad as kl

    monkeypatch.setattr(kl, "_SORT_ELEMENTS", 6)  # Two rows and a partial final chunk.
    metadata = torch.tensor([42])

    def make_metadata(*dims, **kwargs):
        assert dims == (2, 1, 4)
        assert kwargs["batch_size"] == 1 and kwargs["topk"] == 3
        assert kwargs["layout_q"] == kwargs["layout_k"] == "TND"
        assert kwargs["mask_mode"] == 3 and kwargs["cmp_ratio"] == 1
        assert kwargs["max_seqlen_q"] == kwargs["max_seqlen_k"] == 3
        return metadata

    def grad(q, k, w, indices, target, **kwargs):
        assert q.dtype == k.dtype == torch.bfloat16 and w.dtype == torch.float32
        assert kwargs["metadata"] is metadata and kwargs["cmp_ratio"] == 1
        assert "max_seqlen_q" not in kwargs and "max_seqlen_k" not in kwargs
        assert indices.tolist() == [[[0, -1, -1]], [[1, 0, -1]], [[2, 1, -1]]]
        assert target.tolist() == [[[0, 0, 0]], [[0.375, 0.125, 0]], [[0.125, 0.125, 0]]]
        prob = torch.tensor([[[1, math.nan, math.nan]], [[0.5, 0.5, math.nan]], [[0.5, 0.5, math.nan]]])
        return q, k * 2, w * 3, prob

    vendor.sparse_lightning_indexer_kl_loss_grad_metadata = make_metadata
    vendor.sparse_lightning_indexer_kl_loss_grad = grad
    _dispatch(monkeypatch, "sli_kl_loss")
    inputs = [torch.ones(shape, requires_grad=True) for shape in ((3, 2, 4), (3, 1, 4), (3, 2))]
    # One ignored row, one half-mass row, and one exact match after normalization.
    target = torch.tensor([[[0, 0, 0]], [[0, 0.375, 0.125]], [[0.125, 0, 0.125]]], requires_grad=True)
    packed = PackedAttentionMetadata.from_boundaries(torch.tensor([0, 3], dtype=torch.int32), 3)
    slots = torch.tensor([[[0, -1, -1], [-1, 1, 0], [2, -1, 1]]])
    q, k, w = inputs
    loss = attention.packed_indexer_kl_sum(
        q[None], k.transpose(0, 1), w[None], slots, target.transpose(0, 1),
        packed, ratio=1,
    )
    assert loss.item() == pytest.approx(0.5 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5)))
    (loss * 0.25).backward()
    assert target.grad is None
    for i, tensor in enumerate(inputs, 1):
        torch.testing.assert_close(tensor.grad, tensor.detach() * (i * 0.25), rtol=0, atol=0)
