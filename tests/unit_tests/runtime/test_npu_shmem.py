"""Heap sizing, peer windows and stream-ordered barriers for the Ascend SHMEM runtime."""

import os
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from unit_tests.runtime.npu_shmem_fixtures import npu_shmem_env
from torchturbo.runtime.npu import NpuRuntime


def _check_collective_layout(rank, rendezvous):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        shmem = NpuRuntime().shmem
        with pytest.raises(RuntimeError, match="must match across WORLD"):
            shmem.prepare_heap([128, None] if rank == 0 else [None, 128])
        assert shmem.prepare_heap([None, None]) == 0
        assert shmem.prepare_heap([128, 64]) >= 192
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_world_ranks_agree_on_the_layout_before_allocating(tmp_path, monkeypatch):
    monkeypatch.delenv("NPU_SHMEM_SYMMETRIC_SIZE", raising=False)
    mp.spawn(_check_collective_layout, args=(tmp_path / "shmem",), nprocs=2)


def test_heap_supports_both_automatic_sizing_and_an_explicit_limit(monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("NPU_SHMEM_SYMMETRIC_SIZE", raising=False)
    shmem = NpuRuntime().shmem
    histogram, weights, gradients = 32768, 720 << 20, 1440 << 20
    layout = [histogram, weights, gradients]
    capacity = shmem.prepare_heap(layout)
    assert capacity >= sum(layout)
    assert int(os.environ["NPU_SHMEM_SYMMETRIC_SIZE"]) == capacity

    monkeypatch.setenv("NPU_SHMEM_SYMMETRIC_SIZE", "2G")
    with pytest.raises(ValueError, match="NPU_SHMEM_SYMMETRIC_SIZE"):
        shmem.prepare_heap(layout)
    monkeypatch.setenv("NPU_SHMEM_SYMMETRIC_SIZE", "2.5G")
    assert shmem.prepare_heap(layout) == 5 << 29


def test_unfinished_weight_barrier_allows_token_exchange_to_complete(npu_shmem_env):
    runtime, group = npu_shmem_env
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    if size < 2:
        pytest.skip("Requires at least two NPU ranks")
    window, handle = runtime.allocate_communication_buffer(
        1, dtype=torch.float32, device=runtime.device, group=group,
    )
    weight_stream = runtime.new_stream()
    tokens = torch.arange(size, dtype=torch.int32, device=runtime.device) + rank * size
    received = torch.empty_like(tokens)
    # Initialize HCCL before deliberately delaying all but the first barrier participant.
    dist.all_to_all_single(received, tokens, group=group)
    runtime.synchronize()
    if rank == 0:
        with runtime.stream(weight_stream):
            handle.barrier()
    exchange = dist.all_to_all_single(received, tokens, group=group, async_op=True)
    progressed = True
    if rank != 0:
        try:
            deadline = time.monotonic() + 30
            while not exchange.is_completed() and time.monotonic() < deadline:
                time.sleep(0.01)
            progressed = exchange.is_completed()
        finally:
            with runtime.stream(weight_stream):
                handle.barrier()
    exchange.wait()
    weight_stream.synchronize()
    all_progressed = torch.tensor(int(progressed), device=runtime.device)
    dist.all_reduce(all_progressed, op=dist.ReduceOp.MIN, group=group)
    assert all_progressed.item(), "Token exchange waited for the weight barrier"
    torch.testing.assert_close(received.cpu(), torch.arange(size, dtype=torch.int32) * size + rank)
    del handle, window
    runtime.shmem.release_unused()


def test_stream_ordered_peer_writes_with_ep_rank_numbering(npu_shmem_env):
    runtime, world = npu_shmem_env
    size, rank = dist.get_world_size(world), dist.get_rank(world)
    if size < 2:
        pytest.skip("Requires at least two NPU ranks")
    # On four or more devices each EP group contains nonadjacent WORLD ranks.
    stride = 2 if size >= 4 and size % 2 == 0 else 1
    groups = [dist.new_group(list(range(start, size, stride))) for start in range(stride)]
    group = groups[rank % stride]
    try:
        members = dist.get_process_group_ranks(group)
        local_rank = dist.get_rank(group)
        peer = (local_rank + 1) % len(members)
        sender = members[(local_rank - 1) % len(members)]
        local, handle = runtime.allocate_communication_buffer(
            64, dtype=torch.float32, device=runtime.device, group=group,
        )
        remote = handle.get_buffer(peer, local.shape, local.dtype)
        stream = runtime.new_stream()
        stream.wait_stream(runtime.current_stream())
        with runtime.stream(stream):
            local.fill_(rank)
            handle.barrier()
            before = remote.clone()
            handle.barrier()
            remote.fill_(100 + rank)
            handle.barrier()
            after = local.clone()
        stream.synchronize()
        torch.testing.assert_close(before.cpu(), torch.full((64,), float(members[peer])))
        torch.testing.assert_close(after.cpu(), torch.full((64,), float(100 + sender)))

        # A peer view can outlive its original window on another member.
        del local, handle
        if local_rank != 0:
            del remote
        runtime.shmem.release_unused()
        if local_rank == 0:
            torch.testing.assert_close(remote.cpu(), torch.full((64,), float(100 + rank)))
            del remote
        runtime.shmem.release_unused()
    finally:
        dist.destroy_process_group(group)
