"""CPU substitutes for the virtual-expert backend used by MoE layer tests."""

import torch
import torch.distributed as dist


def use_cpu_stream_stubs(monkeypatch, runtime):
    """Run MoonEP's stream and event calls synchronously on CPU tensors."""
    monkeypatch.setattr(type(runtime), "supports_async_streams", True)
    monkeypatch.setattr(runtime, "new_stream", torch.cpu.Stream)
    monkeypatch.setattr(runtime, "current_stream", torch.cpu.current_stream)
    monkeypatch.setattr(runtime, "stream", torch.cpu.stream)
    monkeypatch.setattr(runtime, "new_event", torch.cpu.Event)
    monkeypatch.setattr(runtime, "synchronize_stream", lambda stream: None)
    monkeypatch.setattr(runtime, "record_stream", lambda tensor, stream: None)


def _install_expert_ops(monkeypatch, dispatcher, plan, *, distributed):
    use_cpu_stream_stubs(monkeypatch, dispatcher.device_runtime)

    def push(fc1, fc2, copies, *, ep_group, out, buffer_handle, dtype):
        placements = copies[dist.get_rank(ep_group)]
        occupied = placements >= 0
        expert_ids = placements[occupied]
        for bank, slots in zip((fc1, fc2), out, strict=True):
            assert bank.dtype == dtype
            if distributed:
                sources = bank.new_empty((copies.numel(), *bank.shape[1:]))
                dist.all_gather_into_tensor(sources, bank.contiguous(), group=ep_group)
                slots[occupied] = sources[expert_ids]
            else:
                slots[occupied] = bank[expert_ids % len(bank)]

    def reduce(grad_bank, replicas, copies, *, ep_group, dtype, **kwargs):
        assert grad_bank.dtype == dtype
        rank = dist.get_rank(ep_group)
        slots = (copies[rank] >= 0).nonzero().flatten()
        expert_ids = copies[rank, slots]
        if distributed:
            # Sum all replica contributions by logical expert, then return each rank's rows.
            contributions = grad_bank.new_zeros((copies.numel(), *grad_bank.shape[1:]))
            contributions.index_add_(0, expert_ids, replicas[slots])
            dist.all_reduce(contributions, group=ep_group)
            grad_bank.add_(contributions.narrow(0, rank * len(grad_bank), len(grad_bank)))
        else:
            grad_bank.index_add_(0, expert_ids % len(grad_bank), replicas[slots])

    replacements = {
        "plan_virtual_expert_routes": plan,
        "virtual_expert_weight_exchange": push,
        "virtual_expert_grad_reduce": reduce,
    }
    get_impl = dispatcher.get_impl

    def select(name, *, impl=None):
        if name in replacements:
            return replacements[name]
        return get_impl(name, impl=impl)

    monkeypatch.setattr(dispatcher, "get_impl", select)


def use_mirrored_experts(monkeypatch, dispatcher):
    """Keep routes on rank zero using mirrored weights on its peer."""
    def plan(ids, *, workspace):
        num_experts = workspace.gathered_counts.size(1)
        local = num_experts // 2
        remote = ids[ids >= local].unique().flip(0)
        copies = ids.new_full((2, local), -1)
        copies[0, :len(remote)] = remote
        copies[1, :len(remote)] = remote - local
        slots = torch.arange(num_experts)
        slots[remote] = local + torch.arange(len(remote))
        return slots[ids], copies

    _install_expert_ops(monkeypatch, dispatcher, plan, distributed=False)


def use_distributed_experts(monkeypatch, dispatcher):
    """Copy distinct owners' weights and return replica gradients across a real Gloo group."""
    def plan(ids, *, workspace):
        size, num_experts = workspace.gathered_counts.shape
        rank = workspace.rank
        local = num_experts // size
        # Alternate assignments between the owner and its replica on the next rank.
        owner, slot = ids // local, ids % local
        replica = ((torch.arange(ids.numel()).reshape_as(ids) + rank) % 2).bool()
        used = ids.new_zeros((size, local))
        used[owner[replica], slot[replica]] = 1
        dist.all_reduce(used, op=dist.ReduceOp.MAX, group=workspace.ep_group)
        # The planner fills a contiguous prefix on each destination rank.
        copies = ids.new_full((size, local), -1)
        replica_slot = used.cumsum(dim=1) - 1
        for src in range(size):
            active = used[src].nonzero().flatten()
            copies[(src + 1) % size, :len(active)] = src * local + active
        destination = (owner + replica.long()) % size
        runtime_slot = torch.where(replica, local + replica_slot[owner, slot], slot)
        return destination * (2 * local) + runtime_slot, copies

    _install_expert_ops(monkeypatch, dispatcher, plan, distributed=True)
