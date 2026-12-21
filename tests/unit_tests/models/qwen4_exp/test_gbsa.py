import pytest
import torch

from torchturbo.ops.providers.npu import gbsa


def test_packed_query_slice_forward_and_backward(monkeypatch):
    # Sample [3, 10), local queries [8, 10): block 0 plus a growing causal tail.
    ids = torch.tensor([[[3, 4, 5, 6, 7, 8, -1], [3, 4, 5, 6, 7, 8, 9]]])
    query, key, value = [torch.randn(1, n, 1, 16, dtype=torch.bfloat16, requires_grad=True) for n in (2, 10, 10)]

    def forward(q, k, v, indices, counts, block_shape, **options):
        assert options["layout_sparse_pattern"] == 4 and block_shape == [1, 4]
        assert indices.tolist() == [[[0], [0]]] and counts.tolist() == [[1, 1]]
        torch.testing.assert_close((k, v), (key[0, 3:10], value[0, 3:10]))
        return q.clone(), q.new_zeros(2, 1, 1)

    def backward(q, k, v, dout, output, lse, indices, counts, block_shape, **options):
        assert options["layout_sparse_pattern"] == 0
        assert indices.shape == (1, 1, 2, 1) and counts.shape == (1, 1, 2)
        return dout, torch.ones_like(k), torch.full_like(v, 2)

    monkeypatch.setattr(gbsa, "_load_gbsa_ops", lambda: (lambda *a, **kw: None, forward, backward))

    def attend(q, k, v):
        return gbsa.qsa_gbsa_attention(q, k, v, ids, torch.tensor([0, 3, 10]), block_size=4, query_offset=8)

    output = attend(query, key, value)
    torch.testing.assert_close(output, query)
    output.sum().backward()
    torch.testing.assert_close(query.grad, torch.ones_like(query))
    for tensor, grad in [(key, 1), (value, 2)]:
        assert not tensor.grad[:, :3].any()
        assert (tensor.grad[:, 3:] == grad).all()

    # Deterministic mode permits this same forward when backward is disabled.
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    torch.testing.assert_close(attend(query.detach(), key.detach(), value.detach()), query)
    with pytest.raises(ValueError, match="deterministic training"):
        attend(query.detach(), key.detach(), value)
    with torch.no_grad():
        torch.testing.assert_close(attend(query, key, value), query)


def _padding_attention(q, k, v):
    ids = torch.full((1, 2, 3), -1, dtype=torch.int32)
    return gbsa.qsa_gbsa_attention(q, k, v, ids, torch.tensor([0, 2]), block_size=2, query_offset=2)


@pytest.mark.parametrize("fill", [1.0, float("nan"), float("inf")])
def test_padding_rank_keeps_kv_gradient_edges(fill):
    q, k, v = [torch.full((1, n, 1, 16), fill, dtype=torch.bfloat16, requires_grad=True) for n in (2, 4, 4)]
    output = _padding_attention(q, k, v)
    torch.testing.assert_close(output, torch.zeros_like(q))
    assert all(not grad.any() for grad in torch.autograd.grad(output.sum(), (q, k, v)))


@pytest.mark.parametrize("block_size,width,dtype,error", [
    (0, 3, torch.bfloat16, "block size"),
    (2, 1027, torch.bfloat16, "512 complete blocks"),
    (2, 3, torch.float32, "FP16 or BF16"),
])
def test_gbsa_rejects_unsupported_inputs_before_dispatch(block_size, width, dtype, error):
    q = torch.ones(1, 1, 1, 16, dtype=dtype)
    ids = torch.full((1, 1, width), -1, dtype=torch.int32)
    with pytest.raises(ValueError, match=error):
        gbsa.qsa_gbsa_attention(q, q, q, ids, torch.tensor([0, 1]), block_size=block_size)


def test_real_gbsa_matches_native_gradients():
    from torchturbo.ops.providers.native.qsa import TorchQsaAttention

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or not gbsa.NpuGbsaQsaAttention().available():
        pytest.skip("requires NPU, GBSA and GBSAG")
    inputs = [torch.randn(1, n, 1, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
              for n in (2, 8, 8)]
    ids = torch.tensor([[[0, 1, 2, 3, 4, 5, 6], [4, 5, 6, 7, -1, -1, -1]]], dtype=torch.int32, device="npu")
    bounds = ids.new_tensor([0, 8])
    probe = torch.randn_like(inputs[0])

    def run(attention):
        out = attention(*inputs, ids, bounds, block_size=4, query_offset=6)
        return out, torch.autograd.grad(out, inputs, probe)

    torch.testing.assert_close(run(gbsa.qsa_gbsa_attention), run(TorchQsaAttention()), atol=0.02, rtol=0.02)


def _padding_sp_worker(rank, path):
    import torch.distributed as dist
    from torchturbo.models.modules.attention.ulysses import all_gather_sp_with_grad_reduce

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        local = torch.ones(1, 2, 1, 16, dtype=torch.bfloat16, requires_grad=True)
        gathered = all_gather_sp_with_grad_reduce(local, 1, dist.group.WORLD, 2)
        out = gathered if rank == 0 else _padding_attention(local, gathered, gathered)
        out.sum().backward()
        torch.testing.assert_close(local.grad, torch.ones_like(local))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_padding_rank_joins_remote_kv_backward(tmp_path):
    torch.multiprocessing.spawn(_padding_sp_worker, args=(str(tmp_path / "sp"),), nprocs=2)
