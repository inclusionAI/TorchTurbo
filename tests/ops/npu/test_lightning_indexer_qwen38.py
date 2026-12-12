"""Exercise competitive top-k through the packed LIv2 provider on NPU."""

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
    query[0, :, 1] = 4
    query[1, :, 2] = 4
    boundaries = torch.tensor([0, 4, 20], device=query.device, dtype=torch.int32)
    options = dict(query_offset=18, block_size=4, topk=1)
    actual = provider(query, keys, boundaries, **options)
    expected = TorchQsaIndexer()(query, keys, boundaries, **options)
    torch.testing.assert_close(actual, expected)
    assert actual[0, :, 0].tolist() == [8, 12]
