import pytest
import torch

from torchturbo.ops.providers.native.qsa import TorchQsaIndexer
from torchturbo.ops.providers.npu.liv2 import NpuLiv2QsaIndexer


def test_liv2_selects_by_score():
    pytest.importorskip("torch_npu")
    provider = NpuLiv2QsaIndexer()
    if not torch.npu.is_available() or not provider.available():
        pytest.skip("requires NPU and CANN LIv2")
    query = torch.zeros(2, 4, 128, device="npu", dtype=torch.bfloat16)
    keys = query.new_zeros(5, 128)
    keys[1:5, :4] = torch.eye(4, device=query.device, dtype=query.dtype)
    query[:, :, :3] = query.new_tensor([[2, 4, 0], [2, 0, 4]])[:, None, :]
    boundaries = query.new_tensor([0, 4, 20], dtype=torch.int32)
    options = dict(query_offset=18, block_size=4, topk=2)
    actual = provider(query, keys, boundaries, **options)
    expected = TorchQsaIndexer()(query, keys, boundaries, **options)
    # Compare whole blocks in any order, keeping the exact causal tail.
    for row, reference in zip(actual[0].tolist(), expected[0].tolist(), strict=True):
        assert sorted((row[:4], row[4:8])) == sorted((reference[:4], reference[4:8]))
        assert row[8:] == reference[8:]
    assert expected[0, :, 0].tolist() == [8, 12]
