import pytest
import torch

from torchturbo.ops import OpDispatcher, registry
from torchturbo.runtime.npu import NpuRuntime
from torchturbo.ops.providers.native.qsa import TorchQsaIndexer
from torchturbo.ops.providers.npu import gbsa, liv2, qsa


@pytest.mark.parametrize("offset,length,key_slices",
                         [(0, 12, [[1], [2, 3, 4, 5]]), (5, 5, [[2, 3, 4]]), (11, 1, [])])
def test_packed_indexers_meet_gbsa_contract(monkeypatch, offset, length, key_slices):
    boundaries = torch.tensor([0, 3, 11], dtype=torch.int32)
    query = torch.ones(length, 2, 1)
    keys = torch.arange(1, 6).float().view(-1, 1)
    seen_keys = []

    def kernel(q, k, weights, budget, *, cmp_residual_k, **kwargs):
        assert kwargs["layout_q"] == kwargs["layout_k"] == "BSND"
        assert q.shape[0] == k.shape[0] == k.shape[2] == 1
        assert weights.shape == q.shape[:-1]
        seen_keys.append(k[0, :, 0, 0].tolist())
        # Increasing key scores select the most recent complete blocks first.
        end = k.shape[1] * 2 + cmp_residual_k.item()
        complete = torch.arange(end - q.shape[1] + 1, end + 1) // 2
        blocks = complete[:, None] - 1 - torch.arange(budget)
        return (blocks.clamp_min(-1).int()[None, :, None],)

    monkeypatch.setattr(liv2, "_load_liv2", lambda: kernel)
    # Two aligned block slots followed by the implicit tail slot, then a padding row.
    expected = torch.tensor([
        [-1, -1, -1, -1, 0], [0, 1, -1, -1, -1], [0, 1, -1, -1, 2],
        [-1, -1, -1, -1, 3], [3, 4, -1, -1, -1], [3, 4, -1, -1, 5],
        [5, 6, 3, 4, -1], [5, 6, 3, 4, 7], [7, 8, 5, 6, -1],
        [7, 8, 5, 6, 9], [9, 10, 7, 8, -1], [-1, -1, -1, -1, -1],
    ], dtype=torch.int32)
    for indexer in (TorchQsaIndexer(), liv2.NpuLiv2QsaIndexer()):
        ids = indexer(query, keys, boundaries, query_offset=offset, block_size=2, topk=2)
        torch.testing.assert_close(ids, expected[None, offset:offset + length])
    assert seen_keys == key_slices


@pytest.mark.parametrize("indexer", ["torch_qsa_indexer", "npu_liv2_qsa_indexer"])
@pytest.mark.parametrize("attention", ["npu_flash_qsa_attention", "npu_gbsa_qsa_attention"])
def test_qsa_overrides(monkeypatch, indexer, attention):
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
    # Both scores round to one at projection precision; FP32 selects block 1.
    args = (torch.ones(1, 1, 1), torch.tensor([[1.0], [1.0001]]), torch.tensor([0, 2]))
    kwargs = dict(query_offset=1, block_size=1, topk=1, projection_dtype=dtype)

    def kernel(q, k, weights, topk, **options):
        assert q.dtype == k.dtype == dtype
        return (torch.zeros((1, 1, 1, topk), dtype=torch.int32),)

    monkeypatch.setattr(liv2, "_load_liv2", lambda: kernel)
    select = OpDispatcher(device_runtime=NpuRuntime(), registry=registry).qsa_indexer
    assert select(*args, **kwargs).item() == 1
    assert liv2.NpuLiv2QsaIndexer()(*args, **kwargs).item() == 0
    assert select(*args, impl="npu_liv2_qsa_indexer", **kwargs).item() == 0
