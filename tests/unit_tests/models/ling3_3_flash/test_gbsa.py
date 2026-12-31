"""Exercise GBSA discovery and the Ascend ABI without loading a device library."""

import sys
from types import SimpleNamespace

import pytest
import torch

from torchturbo.ops import OpBinding, OpDispatcher, OpPolicy, OpRegistry, registry
from torchturbo.ops.plugins import OpPluginSpec
from torchturbo.ops.providers.native.gbsa import TorchGenericBlockSparseAttention
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.runtime.npu import NpuRuntime

OP = "generic_block_sparse_attention"


def _dispatcher(policy):
    return OpDispatcher(device_runtime=NpuRuntime(), registry=registry, default_policy=policy)


@pytest.mark.parametrize("forward_only", [False, True])
def test_missing_or_incomplete_extension(monkeypatch, forward_only):
    extension = None
    if forward_only:
        extension = SimpleNamespace(ops=SimpleNamespace(
            generic_block_sparse_attention_metadata=lambda: None,
            generic_block_sparse_attention=lambda: None,
        ))
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", extension)
    auto = _dispatcher(OpPolicy.AUTO)
    assert auto.get_impl(OP).op_spec().impl_name == "torch_generic_block_sparse_attention"
    with pytest.raises(RuntimeError, match="unavailable"):
        auto.csa_attention(
            torch.ones(2, 1, 2), torch.ones(2, 1, 2), torch.zeros(2, 1, dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32), torch.tensor([0, 2]), query_offset=0,
            block_size=2, value_dim=1, softmax_scale=1.0, impl="npu_generic_block_sparse_attention",
        )
    with pytest.raises(RuntimeError, match="unavailable"):
        _dispatcher(OpPolicy.CUSTOM).get_impl(OP)


@pytest.mark.parametrize("key_shape", [(4, 2, 576), (4, 1, 512)])
def test_gbsa_rejects_invalid_shared_key_before_metadata(monkeypatch, key_shape):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid shared K reached CANN")

    kernels = SimpleNamespace(
        generic_block_sparse_attention_metadata=unexpected,
        generic_block_sparse_attention=unexpected,
        generic_block_sparse_attention_grad=unexpected,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=kernels))
    with pytest.raises(ValueError, match="one KV head"):
        _dispatcher(OpPolicy.AUTO).generic_block_sparse_attention(
            torch.zeros(4, 32, 576, dtype=torch.bfloat16), torch.zeros(key_shape, dtype=torch.bfloat16),
            torch.zeros(4, 512, dtype=torch.int32), torch.zeros(4, dtype=torch.int32), 1 / 24,
            lengths_q=(4,), lengths_kv=(4,), value_dim=512, block_size=4,
        )


def test_csa_attention_honors_gbsa_override_and_explicit_impl():
    def plugin(q, k, indices, counts, scale, **kwargs):
        assert len(q) == len(indices) == len(counts) == 5
        assert len(k) == 7
        assert kwargs == {"lengths_q": (2, 3), "lengths_kv": (4, 3), "block_size": 2, "value_dim": 2}
        return q[..., :2] * scale

    local_registry = OpRegistry()
    local_registry.register(TorchGenericBlockSparseAttention.op_spec())
    binding = OpBinding(op_name=OP, impl_name="test::gbsa", target=plugin, devices=())
    dispatcher = OpDispatcher(
        device_runtime=CpuRuntime(), registry=local_registry, default_policy=OpPolicy.NATIVE,
        overrides={OP: binding.impl_name}, plugin_specs=[OpPluginSpec("test", [binding])],
    )
    q, k = torch.ones(7, 2, 3), torch.ones(9, 1, 3)
    ids = torch.zeros(7, 1, dtype=torch.int32)
    counts = torch.tensor([1, 1, 0, 1, 1, 0, 0], dtype=torch.int32)
    cu = torch.tensor([0, 2, 6, 9])
    opts = {"query_offset": 4, "block_size": 2, "value_dim": 2, "softmax_scale": 0.5}
    out = dispatcher.csa_attention(q, k, ids, counts, cu, **opts)
    assert torch.all(out[:5] == 0.5) and not out[5:].count_nonzero()

    # A per-call implementation takes precedence over the configured GBSA plugin.
    native = dispatcher.csa_attention(
        q, k, ids, counts, cu, impl="torch_generic_block_sparse_attention", **opts,
    )
    assert torch.all(native[:5] == 1) and not native[5:].count_nonzero()


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("lengths", [(5, 3), (9, 1, 1, 1, 1, 1)])
def test_shared_kv_and_packed_backward(monkeypatch, lengths, heads):
    nq = sum(lengths)
    kv_lengths = (lengths[0] + 4, *lengths[1:])
    q = torch.randn(nq, heads, 576, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(nq + 4, 1, 576, dtype=torch.bfloat16, requires_grad=True)
    counts = torch.cat(
        [
            torch.arange(nk - length + 1, nk + 1) // 4
            for nk, length in zip(kv_lengths, lengths, strict=True)
        ]
    ).int()
    indices = torch.arange(512, dtype=torch.int32).expand(nq, -1)
    indices = indices.masked_fill(indices >= counts[:, None], -1)
    lse = torch.randn(nq, 64, 1)
    meta = torch.zeros(1024, dtype=torch.int32)
    calls = []

    def metadata(ids, sizes, heads, kv_heads, dim, blocks, **kw):
        assert (heads, kv_heads, dim, blocks) == (64, 1, 576, [1, 4])
        assert torch.equal(ids, indices[None]) and torch.equal(sizes, counts[None])
        assert kw["max_seqlen_q"] == max(lengths)
        assert kw["max_seqlen_kv"] == max(kv_lengths)
        assert kw["cu_seqlens_q"].dtype == kw["cu_seqlens_kv"].dtype == torch.int64
        assert kw["cu_seqlens_q"].diff().tolist() == list(lengths)
        assert kw["cu_seqlens_kv"].diff().tolist() == list(kv_lengths)
        assert kw["layout_sparse_pattern"] == 4 and kw["residual_block_mode"] == 1
        return meta

    def check_kv(key, value, kw):
        assert key.data_ptr() == value.data_ptr()
        assert key.stride() == value.stride() and value.shape[-1] == 512
        assert kw["softmax_scale"] == 0.125 and kw["mask_mode"] == 1
        assert kw["softmax_precision"] == 0 and kw["residual_block_mode"] == 1
        assert kw["layout_q"] == kw["layout_kv"] == "TND"

    def forward(query, key, value, ids, sizes, blocks, **kw):
        check_kv(key, value, kw)
        assert query.shape == (nq, 64, 576)
        torch.testing.assert_close(query[:, :heads], q)
        assert not query[:, heads:].count_nonzero()
        assert kw["metadata"] is meta and kw["return_softmax_lse"]
        assert kw["layout_sparse_pattern"] == 4
        return query[..., :512].contiguous(), lse

    def backward(query, key, value, dy, out, stats, ids, sizes, blocks, **kw):
        check_kv(key, value, kw)
        assert kw["layout_sparse_pattern"] == 0 and "metadata" not in kw
        lq = kw["cu_seqlens_q"].diff().tolist()
        lk = kw["cu_seqlens_kv"].diff().tolist()
        assert sum(lq) == query.size(0) and sum(lk) == key.size(0)
        assert dy.shape == (sum(lq), 64, 512)
        assert torch.all(dy[:, :heads] == 1) and not dy[:, heads:].count_nonzero()
        assert ids.shape == (len(lq), 1, max(lq), 512)
        assert sizes.shape == ids.shape[:-1] and dy.is_contiguous()
        assert sizes.numel() <= 2 * sum(lq)
        start = sum(calls)
        assert torch.equal(stats, lse[start : start + sum(lq)])
        for i, length in enumerate(lq):
            assert torch.equal(ids[i, 0, :length], indices[start : start + length])
            assert torch.equal(sizes[i, 0, :length], counts[start : start + length])
            assert not sizes[i, 0, length:].any()
            start += length
        calls.extend(lq)
        return torch.ones_like(query), torch.ones_like(key), torch.full_like(value, 2)

    kernels = SimpleNamespace(
        generic_block_sparse_attention_metadata=metadata,
        generic_block_sparse_attention=forward,
        generic_block_sparse_attention_grad=backward,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(ops=kernels))
    dispatcher = _dispatcher(OpPolicy.AUTO)
    assert dispatcher.get_impl(OP).op_spec().impl_name == "npu_generic_block_sparse_attention"
    cu = torch.tensor([0, *kv_lengths]).cumsum(0)
    result = dispatcher.csa_attention(
        q, k, indices, counts, cu, query_offset=4, block_size=4, value_dim=512, softmax_scale=0.125,
    )
    torch.testing.assert_close(result, q[..., :512])
    result.sum().backward()
    assert calls == list(lengths)
    assert torch.all(q.grad == 1)
    assert torch.all(k.grad[..., :512] == 3)
    assert torch.all(k.grad[..., 512:] == 1)
