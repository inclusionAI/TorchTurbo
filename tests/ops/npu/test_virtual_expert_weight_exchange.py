"""FC1/FC2 weight transfer on Ascend EP groups."""

import torch
import torch.distributed as dist


def _weight_matrices(rank, dtype):
    # Distinct values identify the owner, the FC and the element within a matrix.
    generator = torch.Generator().manual_seed(683 + rank)
    return tuple(torch.randn((3, *shape), generator=generator).to(dtype) for shape in ((65, 73), (73, 31)))


def test_pointer_tables_push_both_projections_to_the_planned_experts(shmem_ops):
    dispatcher, group = shmem_ops
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    runtime = dispatcher.device_runtime
    device = runtime.device
    copies = torch.full((size, 3), -1, dtype=torch.long)
    for dest in range(size):
        copies[dest, 0] = 0
        copies[dest, 2] = ((dest + 1) % size) * 3 + 1
    banks = tuple(matrix.to(device) for matrix in _weight_matrices(rank, torch.bfloat16))
    # Logical expert IDs need not follow the matrices' storage order.
    order = (2, 0, 1)
    tables = [torch.tensor([bank[i].data_ptr() for i in order], device=device) for bank in banks]
    sizes = [bank.numel() for bank in banks]
    arena, handle = runtime.allocate_communication_buffer(sum(sizes), dtype=torch.bfloat16, device=device, group=group)
    replicas = tuple(part.view_as(bank) for part, bank in zip(arena.split(sizes), banks, strict=True))
    dispatcher.virtual_expert_weight_exchange(
        *tables, copies.to(device), ep_group=group, out=replicas, buffer_handle=handle, ptr_dtype=torch.bfloat16,
    )
    for slot, logical_id in enumerate(copies[rank].tolist()):
        if logical_id >= 0:
            owner, expert = divmod(logical_id, 3)
            expected = _weight_matrices(owner, torch.bfloat16)
            for actual, wanted in zip(replicas, expected, strict=True):
                torch.testing.assert_close(actual[slot].cpu(), wanted[order[expert]], atol=0, rtol=0)
