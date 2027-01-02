"""Global-batch expert-bias feedback for MoE routers."""

from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn as nn

from .router import TopKRouter


@torch.no_grad()
def update_expert_bias(
    model: nn.Module, *, update_rate: float, zero_mean: bool
) -> None:
    """Reduce router-local token counts and apply one global-batch update.

    Routers own their persistent bias and temporary local counters. This
    function only packs counters for the duration of the reduction; it keeps
    no model registry or shared tensor views between steps.
    """
    routers = [
        module
        for module in model.modules()
        if isinstance(module, TopKRouter) and module.expert_bias is not None
    ]
    if not routers:
        return

    for router in routers:
        router._maintain_float32_expert_bias()

    if update_rate:
        by_width: dict[int, list[TopKRouter]] = defaultdict(list)
        for router in routers:
            by_width[router.num_experts].append(router)

        for group in by_width.values():
            counts = torch.stack([
                router.local_tokens_per_expert
                if router.local_tokens_per_expert is not None
                else torch.zeros_like(router.expert_bias)
                for router in group
            ])
            # Counts are collected before EP dispatch. Every data/sequence
            # token contributes once; routers without a local forward add zero.
            if dist.is_initialized():
                dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            updates = (counts.mean(dim=-1, keepdim=True) - counts).sign_()
            for router, update in zip(group, updates, strict=True):
                router.expert_bias.add_(update, alpha=update_rate)

    for router in routers:
        if zero_mean:
            router.expert_bias.sub_(router.expert_bias.mean())
        counts = router.local_tokens_per_expert
        if counts is not None:
            counts.zero_()


__all__ = ["update_expert_bias"]
