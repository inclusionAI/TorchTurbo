"""One-time expert placement without expert replicas or persistent weight copies."""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


def local_tensor_and_offset(parameter):
    if isinstance(parameter, DTensor):
        _, offset = compute_local_shape_and_global_offset(
            parameter.shape, parameter.device_mesh, parameter.placements,
        )
        return parameter.to_local(), offset
    return parameter, (0,) * parameter.ndim


@torch.no_grad()
def redistribute_blocks(tensor, owned_ids, wanted_ids, group):
    """Exchange complete equally sized blocks; tensor storage remains owned by its parameter."""
    size = dist.get_world_size(group)
    owners = [None] * size
    dist.all_gather_object(owners, list(owned_ids), group=group)
    all_ids = [e for row in owners for e in row]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("The exchange group must own each expert block exactly once")
    wants = [None] * size
    dist.all_gather_object(wants, list(wanted_ids), group=group)
    if sorted(e for row in wants for e in row) != sorted(all_ids):
        raise ValueError("Requested expert placement must be a bijection")
    destination = {e:(rank, i) for rank, row in enumerate(wants) for i,e in enumerate(row)}
    source = {e:rank for rank,row in enumerate(owners) for e in row}
    send_order = sorted(range(len(owned_ids)), key=lambda i: destination[owned_ids[i]])
    block_elements = tensor.numel() // len(owned_ids)
    blocks = tensor.view(len(owned_ids), -1)
    send = blocks.index_select(0, torch.tensor(send_order, device=tensor.device)).flatten()
    outgoing = [sum(destination[e][0] == rank for e in owned_ids) * block_elements
                for rank in range(size)]
    incoming = [sum(source[e] == rank for e in wanted_ids) * block_elements
                for rank in range(size)]
    received = torch.empty(sum(incoming), dtype=tensor.dtype, device=tensor.device)
    dist.all_to_all_single(received, send, output_split_sizes=incoming,
                          input_split_sizes=outgoing, group=group)
    received_ids = [e for rank in range(size) for e in wanted_ids if source[e] == rank]
    positions = {e:i for i,e in enumerate(received_ids)}
    order = torch.tensor([positions[e] for e in wanted_ids], device=tensor.device)
    tensor.copy_(received.view(len(wanted_ids), -1).index_select(0, order).view_as(tensor))


@torch.no_grad()
def permute_parameter_rows(parameter, order):
    local, offset = local_tensor_and_offset(parameter)
    row_shards = ([i for i,p in enumerate(parameter.placements)
                   if isinstance(p, Shard) and p.dim == 0]
                  if isinstance(parameter, DTensor) else [])
    if len(row_shards) > 1:
        raise ValueError("Repeated sharding of the expert row dimension is unsupported")
    if row_shards:
        owned = list(range(offset[0], offset[0] + local.shape[0]))
        redistribute_blocks(local, owned, [order[e] for e in owned],
                            parameter.device_mesh.get_group(row_shards[0]))
    else:
        local.copy_(local.index_select(0, torch.tensor(order, device=local.device)))


@torch.no_grad()
def permute_expert_weights(experts, physical_slots, order, group):
    for attr, rows_per_expert in (
        ("fc1_linear", experts.config.hidden_size),
        ("fc2_linear", experts.config.moe_ffn_hidden_size),
    ):
        parameter = experts.get_submodule(attr).weight
        local, offset = local_tensor_and_offset(parameter)
        if offset[0] % rows_per_expert or local.shape[0] % rows_per_expert:
            raise ValueError("Placement requires complete expert blocks in each FSDP shard")
        start = offset[0] // rows_per_expert
        count = local.shape[0] // rows_per_expert
        slots = physical_slots[start:start + count]
        redistribute_blocks(local, slots, [order[e] for e in slots], group)


@torch.no_grad()
def apply_model_placement(model, plans):
    from torchturbo.models.modules.moe.experts import GroupedMLP
    from torchturbo.models.modules.moe.moe_layer import MoELayer

    modules = {name:m for name,m in model.named_modules() if isinstance(m, MoELayer)}
    if set(plans) != set(modules):
        raise ValueError("Placement layer names must match the prepared model")
    for name,module in modules.items():
        order = plans[name]
        if sorted(order) != list(range(module.config.num_moe_experts)):
            raise ValueError(f"Placement is not a bijection for {name}")
        if order == list(range(len(order))):
            continue
        if not isinstance(module.experts, GroupedMLP) or module.experts.use_te:
            raise ValueError("Placement prototype requires native experts without adapters")
    changed = 0
    for module in modules.values():
        module.token_dispatcher._expert_placement = None
    for name,module in modules.items():
        order = plans[name]
        if order == list(range(len(order))):
            continue
        permute_expert_weights(module.experts, module.local_expert_indices, order, dist.group.WORLD)
        physical_to_logical = torch.tensor(order, dtype=torch.long, device=module.router.weight.device)
        logical_to_physical = torch.empty_like(physical_to_logical)
        logical_to_physical[physical_to_logical] = torch.arange(len(order), device=physical_to_logical.device)
        module.token_dispatcher._expert_placement = (physical_to_logical, logical_to_physical)
        changed += 1
    return changed


def install_dispatch_mapping() -> None:
    """Translate dispatcher inputs while keeping router entries logical."""
    from torchturbo.models.modules.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    previous = MoEAlltoAllTokenDispatcher.dispatch_preprocess

    def preprocess(
        self, hidden_states, routing_map, probs=None,
        *, expert_indices=None,
    ):
        layout = getattr(self, "_expert_placement", None)
        if layout is not None:
            order, inverse = layout
            probs = probs.index_select(1, order)
            routing_map = routing_map.index_select(1, order)
            if expert_indices is not None:
                expert_indices = inverse[expert_indices]
        return previous(
            self, hidden_states, routing_map, probs,
            expert_indices=expert_indices,
        )
    MoEAlltoAllTokenDispatcher.dispatch_preprocess = preprocess
