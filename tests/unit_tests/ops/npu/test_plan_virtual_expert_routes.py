"""MoonEP placement and remapping through the Ascend planner under torchrun."""

from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist

from torchturbo.ops.moe import VirtualExpertPlannerWorkspace


@contextmanager
def planner_workspace(runtime, num_experts, group):
    workspace = VirtualExpertPlannerWorkspace(
        num_experts=num_experts, device=runtime.device, group=group, runtime=runtime,
    )
    try:
        yield workspace
    finally:
        workspace.destroy()
        runtime.shmem.release_unused()


# Hand-derived from Megatron-LM 928ce7ce, virtual_expert_triton.py (alignment=1).
@pytest.mark.parametrize("topk,routes,mapped_routes,copy_table", [
    pytest.param(
        2, [[[0, 1], [1, 0]]] * 2, [[[6, 1], [1, 6]]] * 2,
        [[-1, -1], [0, -1]], id="hot-owner",
    ),
    pytest.param(
        2, [[[0, 1], [2, 3], [0, 1], [2, 3]]] * 2,
        [[[13, 12], [2, 3], [13, 12], [2, 3]]] * 2,
        [[-1, -1, -1, -1], [1, 0, -1, -1]], id="replica-slot-ties",
    ),
    pytest.param(
        2, [[[0, 2], [0, 1]], [[0, 1], [0, 1]]],
        [[[0, 4], [6, 1]], [[6, 1], [6, 1]]],
        [[-1, -1], [0, -1]], id="cross-source-occurrences",
    ),
    pytest.param(
        1,
        [
            [[0], [1], [2], [3], [4], [5]],
            [[0], [1], [2], [3], [4], [5]],
            [[0], [1], [2], [3], [6], [2]],
            [[0], [1], [0], [2], [3], [0]],
        ],
        [
            [[0], [1], [4], [2], [8], [9]],
            [[14], [1], [4], [5], [8], [9]],
            [[14], [1], [4], [5], [12], [10]],
            [[14], [1], [14], [10], [5], [14]],
        ],
        [[3, -1], [-1, -1], [2, -1], [0, -1]], id="whole-receiver-deficit",
    ),
    pytest.param(2, [[], []], [[], []], [[-1, -1], [-1, -1]], id="empty"),
])
def test_planner_matches_megatron_routes_and_copy_table(shmem_ops, topk, routes, mapped_routes, copy_table):
    dispatcher, world = shmem_ops
    size = len(routes)
    world_size = dist.get_world_size(world)
    if world_size % size:
        pytest.skip(f"Requires EP groups of {size}")
    groups = [
        dist.new_group(list(range(start, start + size))) for start in range(0, world_size, size)
    ]
    group = groups[dist.get_rank(world) // size]
    try:
        rank = dist.get_rank(group)
        runtime = dispatcher.device_runtime
        ids = torch.tensor(routes[rank], dtype=torch.int32, device=runtime.device)
        ids = ids.reshape(-1, topk)
        with planner_workspace(runtime, size * len(copy_table[0]), group) as workspace:
            mapped, copies = dispatcher.plan_virtual_expert_routes(ids, workspace=workspace)
            expected = torch.tensor(mapped_routes[rank], dtype=torch.int32).reshape_as(ids)
            torch.testing.assert_close(mapped.cpu(), expected)
            torch.testing.assert_close(copies.cpu(), torch.tensor(copy_table, dtype=torch.int32))
    finally:
        dist.destroy_process_group(group)


def test_variable_batches_preserve_assignments_and_balance_receivers(shmem_ops):
    dispatcher, group = shmem_ops
    runtime = dispatcher.device_runtime
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    local_experts = 3
    num_experts = local_experts * size
    # One hot owner, one empty sender with distinct experts, then no assignments.
    batches = (
        torch.zeros((173 + rank, 1), dtype=torch.long),
        torch.arange(2 * (3 * rank)).reshape(-1, 2) % num_experts,
        torch.empty((0, 2), dtype=torch.long),
    )
    with planner_workspace(runtime, num_experts, group) as workspace:
        plans = [
            dispatcher.plan_virtual_expert_routes(ids.to(runtime.device), workspace=workspace)
            for ids in batches
        ]
        for ids, (mapped, copies) in zip(batches, plans, strict=True):
            # Verify the plan solely from its two outputs, including older live plans.
            peer_plans = [None] * size
            dist.all_gather_object(peer_plans, (ids, mapped.cpu(), copies.cpu()), group=group)
            owner_ids = torch.arange(num_experts).reshape(size, local_experts)
            slots = torch.cat((owner_ids, peer_plans[0][2]), dim=1).flatten()
            received = torch.zeros(size, dtype=torch.long)
            for logical_ids, runtime_ids, peer_copies in peer_plans:
                torch.testing.assert_close(peer_copies, peer_plans[0][2])
                assert runtime_ids.shape == logical_ids.shape
                assert torch.all((runtime_ids >= 0) & (runtime_ids < slots.numel()))
                torch.testing.assert_close(slots[runtime_ids.long()], logical_ids)
                receivers = runtime_ids.flatten() // (2 * local_experts)
                received += torch.bincount(receivers, minlength=size)
            total = sum(logical_ids.numel() for logical_ids, _, _ in peer_plans)
            quota, remainder = divmod(total, size)
            torch.testing.assert_close(received, quota + (torch.arange(size) < remainder).long())
