"""Check sparse GBSA layout, backward routing, and padding participation."""

import pytest
import torch

from torchturbo.ops.providers.npu import gbsa


def test_packed_query_slice_forward_and_backward(monkeypatch):
    # Sample [3, 10), local queries [8, 10): block 0 plus a growing causal tail.
    ids = torch.tensor([[[3, 4, 5, 6, 7, 8, -1], [3, 4, 5, 6, 7, 8, 9]]])
    query, key, value = [
        torch.randn(1, length, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        for length in (2, 10, 10)
    ]

    def forward(q, k, v, indices, counts, block_shape, **options):
        assert options["layout_sparse_pattern"] == 4 and block_shape == [1, 4]
        assert indices.tolist() == [[[0], [0]]] and counts.tolist() == [[1, 1]]
        torch.testing.assert_close(k, key[0, 3:10])
        torch.testing.assert_close(v, value[0, 3:10])
        return q.clone(), q.new_zeros(2, 1, 1)

    def backward(q, k, v, dout, output, lse, indices, counts, block_shape, **options):
        assert options["layout_sparse_pattern"] == 0
        assert indices.shape == (1, 1, 2, 1) and counts.shape == (1, 1, 2)
        return dout, torch.ones_like(k), torch.full_like(v, 2)

    monkeypatch.setattr(gbsa, "_load_gbsa_ops", lambda: (lambda *a, **kw: None, forward, backward))
    output = gbsa.qsa_gbsa_attention(
        query, key, value, ids, torch.tensor([0, 3, 10]), block_size=4, query_offset=8,
    )
    torch.testing.assert_close(output, query)
    output.sum().backward()
    torch.testing.assert_close(query.grad, torch.ones_like(query))
    for tensor, grad in [(key, 1), (value, 2)]:
        assert tensor.grad[:, :3].count_nonzero() == 0
        assert (tensor.grad[:, 3:] == grad).all()


def test_padding_rank_keeps_kv_gradient_edges():
    q, k, v = [torch.ones(1, n, 1, 16, dtype=torch.bfloat16, requires_grad=True)
               for n in (2, 4, 4)]
    ids = torch.full((1, 2, 3), -1, dtype=torch.int32)
    output = gbsa.qsa_gbsa_attention(q, k, v, ids, torch.tensor([0, 2]), block_size=2, query_offset=2)
    for grad in torch.autograd.grad(output.sum(), (q, k, v)):
        assert grad.count_nonzero() == 0


@pytest.mark.parametrize("row,pos", [
    ([0, 2, -1], 3), ([1, 2, -1], 3), ([2, 3, -1], 2),
    ([0, 1, -1], 2), ([0, 1, 0, 1, -1], 3),
])
def test_unrepresentable_selection_fails(row, pos):
    with pytest.raises(ValueError, match="exact causal tail"):
        gbsa._selected_blocks(torch.tensor([row]), 0, 2, 1, pos)


def test_real_gbsa_matches_native_gradients():
    from torchturbo.ops.providers.native.qsa import TorchQsaAttention

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or not gbsa.NpuGbsaQsaAttention().available():
        pytest.skip("requires NPU, GBSA and GBSAG")
    inputs = [torch.randn(1, n, 1, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
              for n in (2, 8, 8)]
    ids = torch.tensor([[[0, 1, 2, 3, 4, 5, 6], [4, 5, 6, 7, -1, -1, -1]]],
                       dtype=torch.int32, device="npu")
    bounds = torch.tensor([0, 8], dtype=torch.int32, device="npu")
    options = dict(block_size=4, query_offset=6)
    actual = gbsa.qsa_gbsa_attention(*inputs, ids, bounds, **options)
    expected = TorchQsaAttention()(*inputs, ids, bounds, **options)
    probe = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, inputs, probe)
    expected_grads = torch.autograd.grad(expected, inputs, probe)
    for result, reference in zip((actual, *actual_grads), (expected, *expected_grads)):
        torch.testing.assert_close(result, reference, atol=0.02, rtol=0.02)


def _padding_sp_worker(rank, path):
    import torch.distributed as dist
    from torchturbo.models.modules.attention.ulysses import all_gather_sp_with_grad_reduce

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        local = torch.ones(1, 2, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        gathered = all_gather_sp_with_grad_reduce(local, 1, dist.group.WORLD, 2)
        if rank == 0:
            loss = gathered.sum()
        else:
            ids = torch.full((1, 2, 3), -1, dtype=torch.int32)
            loss = gbsa.qsa_gbsa_attention(local, gathered, gathered, ids, torch.tensor([0, 2]),
                                           block_size=2, query_offset=2).sum()
        loss.backward()
        torch.testing.assert_close(local.grad, torch.ones_like(local))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_padding_rank_joins_remote_kv_backward(tmp_path):
    torch.multiprocessing.spawn(_padding_sp_worker, args=(str(tmp_path / "sp"),), nprocs=2)
