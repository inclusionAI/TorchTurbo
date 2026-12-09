"""Check the tensor-level QSA native provider and the padding gradient contract."""

import torch
import torch.nn.functional as F

from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.cpu import CpuRuntime


def test_packed_qsa_attention_matches_dense_attention_and_gradients():
    dispatcher = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    query = torch.randn(1, 5, 4, 8, requires_grad=True)
    key = torch.randn(1, 8, 2, 8, requires_grad=True)
    value = torch.randn(1, 8, 2, 6, requires_grad=True)
    token_ids = torch.tensor(
        [[[-1, -1, 3, 4, -1], [-1, -1, 3, 4, 5], [-1, -1, 3, 4, -1],
          [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]],
        dtype=torch.int32,
    )
    lengths = torch.tensor([0, 3, 7], dtype=torch.int32)
    actual = dispatcher.qsa_attention(
        query, key, value, token_ids, lengths, query_offset=4, block_size=2,
    )
    mask = torch.tensor([
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=torch.bool)
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        attn_mask=mask, enable_gqa=True,
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    inputs = (query, key, value)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    for result, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(result, reference)
