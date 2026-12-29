"""HybridEP routes token rows to experts and combines their weighted outputs."""

import os
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchturbo.ops import OpDispatcher, OpPolicy, registry
from torchturbo.runtime.cpu import CpuRuntime


@pytest.fixture
def dispatcher(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    return OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)


@pytest.mark.parametrize("route_format", ["mask", "cached_ids", "compact"])
def test_hybrid_ep_matches_weighted_experts(dispatcher, route_format):
    # Row 0 still runs expert 2 even though its gate is zero.
    tokens = torch.tensor([[2.], [5.], [7.]], requires_grad=True)
    ids = torch.tensor([[2, 0], [1, 2], [0, 1]], dtype=torch.int32)
    mask = torch.tensor([[True, False, True], [False, True, True], [True, True, False]])
    dense = torch.tensor([[0.5, 9., 0.], [1., 2., 3.], [4., 0.25, 6.]], requires_grad=True)
    if route_format == "compact":
        routes, gates = ids, dense.gather(1, ids.long())
    else:
        routes, gates = mask, dense
    packed, weights, counts, handle = dispatcher.hybrid_ep_dispatch(
        tokens, routes, gates, dist.group.WORLD, 3, 2,
        expert_indices=ids if route_format == "cached_ids" else None,
        dtoh_stream=dispatcher.device_runtime.new_stream(),
    )
    # Counts keep the expert-ids dtype (int32 here, int64 for the mask route).
    torch.testing.assert_close(counts, torch.tensor([2, 2, 2], dtype=counts.dtype))
    torch.testing.assert_close(packed.flatten(), torch.tensor([2., 7., 5., 7., 2., 5.]))
    torch.testing.assert_close(weights, torch.tensor([0.5, 4., 2., 0.25, 0., 3.]))

    # Expert 0 returns x, expert 1 returns 2*x, and expert 2 returns 3*x.
    gains = torch.tensor([1., 2., 3.]).repeat_interleave(counts)
    output = dispatcher.hybrid_ep_combine(packed * (weights * gains)[:, None], handle)
    torch.testing.assert_close(output, torch.tensor([[1.], [65.], [31.5]]))
    output.sum().backward()
    torch.testing.assert_close(tokens.grad, torch.tensor([[0.5], [13.], [4.5]]))
    torch.testing.assert_close(dense.grad, torch.tensor([[2., 0., 6.], [0., 10., 15.], [7., 14., 0.]]))


@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_route_histogram_counts_valid_routes(dispatcher, ids_dtype):
    impl = dispatcher.get_impl("hybrid_ep_dispatch", impl="torch_hybrid_ep_dispatch")
    torch.manual_seed(0)
    num_experts = 6
    for length in (0, 1, 17, 1024):
        ids = torch.randint(0, num_experts, (length,), dtype=torch.int64)
        if length:
            ids[::3] = -1
        ids = ids.to(ids_dtype)
        counts = impl._route_histogram(ids, num_experts)
        # Counts follow the ids dtype; invalid (-1) routes are ignored.
        assert counts.dtype == ids_dtype
        valid = ids[ids >= 0]
        reference = ids.new_zeros(num_experts)
        if valid.numel():
            reference = torch.bincount(valid, minlength=num_experts).to(ids_dtype)
        torch.testing.assert_close(counts, reference)


@pytest.mark.parametrize("route_format", ["mask", "cached_ids", "compact"])
def test_hybrid_ep_can_merge_router_weights_on_unpermute(dispatcher, route_format):
    """Dispatching without probs skips weight transport; combine applies them."""
    tokens = torch.tensor([[2.], [5.], [7.]], requires_grad=True)
    ids = torch.tensor([[2, 0], [1, 2], [0, 1]], dtype=torch.int32)
    mask = torch.tensor([[True, False, True], [False, True, True], [True, True, False]])
    dense = torch.tensor([[0.5, 9., 0.], [1., 2., 3.], [4., 0.25, 6.]], requires_grad=True)
    if route_format == "compact":
        routes, cached_ids = ids, None
        slots = ids.long()
    elif route_format == "cached_ids":
        routes, cached_ids = mask, ids
        slots = ids.long()
    else:
        routes, cached_ids = mask, None
        slots = mask.float().topk(2, dim=-1).indices
    packed, weights, counts, handle = dispatcher.hybrid_ep_dispatch(
        tokens, routes, None, dist.group.WORLD, 3, 2,
        expert_indices=cached_ids, dtoh_stream=dispatcher.device_runtime.new_stream(),
    )
    assert weights is None
    torch.testing.assert_close(packed.flatten(), torch.tensor([2., 7., 5., 7., 2., 5.]))

    # Experts stay unweighted: each expert only scales its input by id plus one.
    gains = torch.tensor([1., 1., 2., 2., 3., 3.])
    gates = dense.gather(1, slots)
    output = dispatcher.hybrid_ep_combine(packed * gains[:, None], handle, probs=gates)
    torch.testing.assert_close(output, torch.tensor([[1.], [65.], [31.5]]))
    output.sum().backward()
    torch.testing.assert_close(tokens.grad, torch.tensor([[0.5], [13.], [4.5]]))
    torch.testing.assert_close(dense.grad, torch.tensor([[2., 0., 6.], [0., 10., 15.], [7., 14., 0.]]))


def _check_dispatch(rank, rendezvous):
    torch.set_num_threads(1)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        ops = OpDispatcher(device_runtime=CpuRuntime(), registry=registry, default_policy=OpPolicy.NATIVE)
        dtoh_stream = ops.device_runtime.new_stream()
        # The first batch sends every valid route to rank zero. Later batches
        # include a rank with no source tokens and a batch empty on both ranks.
        for lengths, expert_owner in [((2, 4), 0), ((0, 3), 1), ((0, 0), 0)]:
            length = lengths[rank]
            routes = torch.tensor([expert_owner * 2 + 1, expert_owner * 2]).repeat(length, 1)
            hidden = (torch.arange(length * 3).reshape(length, 3) + 10 * rank).float().requires_grad_()
            gates = torch.tensor([0.25, 0.75]).repeat(length, 1).requires_grad_()

            packed, packed_gates, counts, handle = ops.hybrid_ep_dispatch(
                hidden, routes, gates, dist.group.WORLD, num_local_experts=2, router_topk=2,
                dtoh_stream=dtoh_stream,
            )
            global_counts = torch.bincount(routes.flatten(), minlength=4)
            dist.all_reduce(global_counts)
            torch.testing.assert_close(counts, global_counts[2 * rank : 2 * rank + 2])
            assert packed.size(0) == counts.sum().item()

            # Each expert scales its input by its global expert ID plus one.
            factors = torch.repeat_interleave(torch.arange(2 * rank + 1, 2 * rank + 3), counts)
            result = ops.hybrid_ep_combine(packed * (packed_gates * factors)[:, None], handle)
            ref_hidden = hidden.detach().clone().requires_grad_()
            ref_gates = gates.detach().clone().requires_grad_()
            expected = ref_hidden * ((routes + 1) * ref_gates).sum(-1, keepdim=True)
            torch.testing.assert_close(result, expected)
            result.sum().backward()
            expected.sum().backward()
            torch.testing.assert_close(hidden.grad, ref_hidden.grad)
            torch.testing.assert_close(gates.grad, ref_gates.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_hybrid_ep_routes_uneven_batches_and_recombines_expert_outputs(tmp_path):
    mp.spawn(_check_dispatch, args=((tmp_path / "hybrid_ep").as_uri(),), nprocs=2)
