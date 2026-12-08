"""Validate the LIv2 adapter independently of a CANN installation."""

import pytest
import torch

from torchturbo.ops import OpDispatcher, registry
from torchturbo.runtime.npu import NpuRuntime
from torchturbo.ops.providers.native.qsa import TorchQsaIndexer
from torchturbo.ops.providers.npu import liv2


@pytest.mark.parametrize("offset,length", [(0, 18), (5, 8), (14, 4), (17, 1)])
def test_liv2_packed_key_cursor_and_causal_tail(monkeypatch, offset, length):
    boundaries = torch.tensor([0, 3, 9, 17], dtype=torch.int32)
    query = torch.ones(length, 2, 1)
    keys = torch.arange(1, 1 + 1 + 3 + 4).float().view(-1, 1)
    ratio, topk = 2, 2

    expected_keys = []
    for start, stop, cursor in [(0, 3, 0), (3, 9, 1), (9, 17, 4)]:
        end = min(stop, offset + length)
        visible = (end - start) // ratio
        if max(start, offset) < end and visible:
            expected_keys.append(keys[cursor:cursor + visible])

    def kernel(q, k, weights, budget, *, cmp_residual_k, **kwargs):
        assert kwargs["layout_q"] == kwargs["layout_k"] == "BSND"
        assert q.shape[0] == k.shape[0] == k.shape[2] == 1
        assert weights.shape == q.shape[:-1]
        prefix = k.shape[1] * ratio + cmp_residual_k.item()
        selected = torch.full((1, q.shape[1], 1, budget), -1, dtype=torch.int32)
        for row in range(q.shape[1]):
            visible = (prefix - q.shape[1] + row + 1) // ratio
            count = min(visible, budget)
            if count:
                selected[0, row, 0, :count] = k[0, :visible, 0, 0].topk(count).indices
        # Verify the absolute compressed-key cursor, even when local rankings coincide.
        torch.testing.assert_close(k[0, :, 0], expected_keys.pop(0))
        return (selected,)

    monkeypatch.setattr(liv2, "_load_liv2", lambda: kernel)
    kwargs = dict(query_offset=offset, block_size=ratio, topk=topk)
    actual = liv2.NpuLiv2QsaIndexer()(query, keys, boundaries, **kwargs)
    expected = TorchQsaIndexer()(query, keys, boundaries, **kwargs)
    assert not expected_keys
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("indexer", ["torch_qsa_indexer", "npu_liv2_qsa_indexer"])
@pytest.mark.parametrize("attention", ["npu_flash_qsa_attention", "npu_gbsa_qsa_attention"])
def test_qsa_overrides(monkeypatch, indexer, attention):
    from torchturbo.ops.providers.npu import gbsa, qsa

    monkeypatch.setattr(liv2, "_load_liv2", lambda: lambda: None)
    monkeypatch.setattr(gbsa, "_load_gbsa_ops", lambda: ())
    monkeypatch.setattr(qsa.NpuFlashQsaAttention, "available", lambda self: True)
    overrides = {"qsa_indexer": indexer, "qsa_attention": attention}
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, overrides=overrides)
    for op, impl in overrides.items():
        assert dispatcher.get_impl(op).op_spec().impl_name == impl
    default = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    assert default.get_impl("qsa_indexer").op_spec().impl_name == "torch_qsa_indexer"
    assert default.get_impl("qsa_attention").op_spec().impl_name == "npu_flash_qsa_attention"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_promoted_rope_dtype_is_preserved_for_native(monkeypatch, dtype):
    query = torch.tensor([[[1.0]]])
    # Both scores round to one at projection precision; FP32 selects block 1.
    keys = torch.tensor([[1.0], [1.0001]])
    lengths = torch.tensor([0, 2])
    kwargs = dict(query_offset=1, block_size=1, topk=1, projection_dtype=dtype)

    def kernel(q, k, weights, topk, **options):
        assert q.dtype == k.dtype == dtype
        return (torch.zeros((1, 1, 1, topk), dtype=torch.int32),)

    monkeypatch.setattr(liv2, "_load_liv2", lambda: kernel)
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    assert dispatcher.qsa_indexer(query, keys, lengths, **kwargs).item() == 1
    assert dispatcher.qsa_indexer(
        query, keys, lengths, impl="npu_liv2_qsa_indexer", **kwargs
    ).item() == 0
