"""Exercise TND Indexer selection and teacher-detached KL through the dispatcher."""

import pytest
import torch

from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.cpu import CpuRuntime


def test_packed_indexer_uses_local_suffix_and_pins_the_last_candidate():
    ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry)
    # Three local queries end at token 9 of the first sample. The second starts at 1.
    query = torch.ones(7, 1, 1)
    weights = torch.ones(7, 1)
    key = torch.tensor([4, 3, 2, 1, 1, 2], dtype=torch.float32).view(-1, 1, 1)
    options = dict(
        cu_seqlens_q=torch.tensor([0, 3, 7]), cu_seqlens_k=torch.tensor([0, 4, 6]),
        cmp_residual_k=torch.tensor([1, 0]), cmp_ratio=2, candidate_block_size=2,
    )
    selected, pool = ops.lightning_indexer_v2(query, key, weights, 3, candidate_topk_blocks=1, **options)
    assert selected.dtype == pool.dtype == torch.int32
    assert selected[:, 0].tolist() == [[0, 1, 2]] * 3 + [[-1] * 3, [0, -1, -1], [0, -1, -1], [0, 1, -1]]
    assert pool[:, 0, 0].tolist() == [1, 1, 1, -1, 0, 0, 0]
    sparse = ops.sparse_lightning_indexer(query, key, weights, 3, pool, **options)
    assert sparse[:3, 0].tolist() == [[2, -1, -1], [2, 3, -1], [2, 3, -1]]
    torch.testing.assert_close(sparse[3:], selected[3:])


def test_sparse_pool_ignores_duplicates_and_invalid_blocks_without_exposing_future_keys():
    ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry)
    pool = torch.tensor([[[1, 1, 2, -1]], [[2, -2, -1, 2**31 - 1]]], dtype=torch.int32)
    selected = ops.sparse_lightning_indexer(
        torch.ones(2, 1, 1), torch.ones(4, 1, 1), torch.ones(2, 1), 4, pool,
        cu_seqlens_q=torch.tensor([0, 2]), cu_seqlens_k=torch.tensor([0, 4]),
        cmp_residual_k=None, cmp_ratio=1, candidate_block_size=2,
    )
    # The first query sees only key 2 within block 1. The second has no valid block.
    assert selected[:, 0].tolist() == [[2, -1, -1, -1], [-1, -1, -1, -1]]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kl_preserves_slot_pairs_and_accumulates_shared_key_gradients(dtype):
    ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
    tokens = 258
    query = torch.ones(tokens, 1, 1, dtype=dtype, requires_grad=True)
    key = torch.ones_like(query)
    key[1] = 2
    key.requires_grad_()
    weights = torch.ones(tokens, 1, requires_grad=True)
    slots = torch.tensor([1, -1, 0], dtype=torch.int32).repeat(tokens, 1, 1)
    target = torch.tensor([0.125, 0.0, 0.375]).repeat(tokens, 1, 1)
    slots[0], target[0] = -1, 0
    target.requires_grad_()
    bounds = torch.tensor([0, tokens])
    loss = ops.sli_kl_loss(
        query, key, weights, slots, target, cu_seqlens_q=bounds, cu_seqlens_k=bounds,
        cmp_residual_k=None, cmp_ratio=1, max_seqlen_q=tokens, max_seqlen_k=tokens,
    )
    # Each valid row has logits [2, 1] and a teacher distribution of mass 0.5.
    prediction = torch.tensor([2.0, 1.0]).softmax(0)
    teacher = torch.tensor([0.25, 0.75])
    expected = 0.5 * (tokens - 1) * (teacher * (teacher / prediction).log()).sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert target.grad is None
    delta = 0.5 * (prediction[0] - teacher[0])
    expected_rows = torch.full_like(weights, delta)
    expected_rows[0] = 0
    torch.testing.assert_close(weights.grad, expected_rows)
    torch.testing.assert_close(query.grad, expected_rows.unsqueeze(-1).to(dtype))
    expected_keys = torch.zeros_like(key)
    expected_keys[1] = (tokens - 1) * delta
    expected_keys[0] = -expected_keys[1]
    torch.testing.assert_close(key.grad, expected_keys, atol=1e-6, rtol=5e-6)
