"""Give native communication/GMM calls a communicator independent of metadata."""
from __future__ import annotations
import torch
import torch.distributed as dist
from torchturbo.models.modules.moe.moe_layer import MoELayer

class NativeCommunicationGroups:
    def __init__(self):
        self.groups = {}
        self.created = []

    def install(self, model):
        local = sorted({tuple(dist.get_process_group_ranks(layer.token_dispatcher.ep_group))
                        for layer in model.modules()
                        if isinstance(layer, MoELayer) and layer.expert_parallel_size > 1})
        memberships = [None] * dist.get_world_size()
        dist.all_gather_object(memberships, local)
        rank = dist.get_rank()
        for ranks in sorted({tuple(r) for groups in memberships for r in groups}):
            group = dist.new_group(ranks=list(ranks), backend="hccl")
            if rank in ranks:
                self.groups[ranks] = group
                self.created.append(group)
        return self.groups

    def close(self):
        if self.created:
            torch.npu.synchronize()
        for group in self.created:
            dist.destroy_process_group(group)
        self.created.clear()
        self.groups.clear()
