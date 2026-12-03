"""Replica wgrads are added to their FC's native gradients on the owning rank."""

import pytest
import torch
import torch.distributed as dist


@pytest.mark.parametrize("has_replicas", [True, False], ids=["shared-experts", "owners-only"])
def test_each_fc_accumulates_into_its_planned_owner_rows(shmem_ops, has_replicas):
    dispatcher, group = shmem_ops
    runtime = dispatcher.device_runtime
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    copies = torch.full((size, 3), -1, dtype=torch.long)
    if has_replicas:
        for peer in range(size):
            copies[peer, 0] = 1
            copies[peer, 2] = ((peer + 1) % size) * 3
    banks = [
        torch.arange(3 * rows * cols, dtype=torch.float32, device=runtime.device).view(3, rows, cols)
        for rows, cols in ((17, 33), (33, 65))
    ]
    arena, handle = runtime.allocate_communication_buffer(
        sum(bank.numel() for bank in banks), dtype=torch.float32, device=runtime.device, group=group,
    )
    order = (2, 0, 1)
    expected = [bank.cpu().clone() for bank in banks]
    for fc in (1, 0):
        bank = banks[fc]
        contribution = torch.arange(1, 4, dtype=bank.dtype, device=bank.device) + 3 * rank
        replica_grads = contribution[:, None, None].expand_as(bank) * (fc + 1)
        owner_ptrs = torch.tensor([bank[i].data_ptr() for i in order], device=bank.device)
        dispatcher.virtual_expert_grad_reduce(
            owner_ptrs, replica_grads, copies.to(bank.device), ep_group=group, grad_buffer=arena,
            arena_offset=banks[0].numel() if fc == 1 else 0, buffer_handle=handle, ptr_dtype=bank.dtype,
        )
        for peer, row in enumerate(copies.tolist()):
            for slot, logical_id in enumerate(row):
                if logical_id >= 0 and logical_id // 3 == rank:
                    expected[fc][order[logical_id % 3]] += (3 * peer + slot + 1) * (fc + 1)
    for bank, wanted in zip(banks, expected, strict=True):
        torch.testing.assert_close(bank.cpu(), wanted, rtol=0, atol=0)


def test_only_current_replicas_contribute_after_replanning(shmem_ops):
    dispatcher, group = shmem_ops
    runtime = dispatcher.device_runtime
    if dist.get_world_size(group) != 2:
        pytest.skip("This routing scenario requires two expert-parallel ranks")
    rank = dist.get_rank(group)
    # Experts 0 and 1 live on rank 0, and experts 2 and 3 live on rank 1.
    owners = torch.tensor([10.0, 20.0], device=runtime.device).view(2, 1, 1)
    owner_ptrs = torch.tensor([row.data_ptr() for row in owners], device=owners.device)
    arena, handle = runtime.allocate_communication_buffer(
        owners.numel(), dtype=owners.dtype, device=owners.device, group=group,
    )
    rounds = (
        # Both ranks send gradients for both experts on their peer.
        ([[2, 3], [0, 1]], ([1, 2], [3, 4]), ([13, 24], [11, 22])),
        # Rank 0 sends nothing and receives 8 for expert 1.
        ([[-1, -1], [1, -1]], ([], [8]), ([13, 32], [11, 22])),
    )
    for copies, replica_grads, expected_owner_grads in rounds:
        dispatcher.virtual_expert_grad_reduce(
            owner_ptrs, owners.new_tensor(replica_grads[rank]).view(-1, 1, 1),
            torch.tensor(copies, device=owners.device), ep_group=group,
            grad_buffer=arena, buffer_handle=handle, ptr_dtype=owners.dtype,
        )
        assert owners.flatten().tolist() == expected_owner_grads[rank]


def test_bf16_owner_and_replica_gradients_accumulate_in_fp32(shmem_ops):
    dispatcher, group = shmem_ops
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    if size < 2:
        pytest.skip("Requires two contributing ranks")
    runtime = dispatcher.device_runtime
    copies = torch.full((size, 1), -1, dtype=torch.long, device=runtime.device)
    copies[:2, 0] = 0
    # 256 + 1 - 256 gives 1 in FP32 but 0 if rounded to BF16 after each addition.
    owner = torch.full((1, 3, 5), 256, device=runtime.device, dtype=torch.bfloat16)
    replica = torch.full_like(owner, 1 if rank == 0 else -256)
    arena, handle = runtime.allocate_communication_buffer(
        owner.numel(), dtype=torch.float32, device=runtime.device, group=group,
    )
    owner_ptrs = torch.tensor([owner[0].data_ptr()], device=owner.device)
    dispatcher.virtual_expert_grad_reduce(
        owner_ptrs, replica, copies, ep_group=group, grad_buffer=arena, buffer_handle=handle,
        ptr_dtype=owner.dtype,
    )
    torch.testing.assert_close(owner.cpu(), torch.full_like(owner.cpu(), 1 if rank == 0 else 256))
