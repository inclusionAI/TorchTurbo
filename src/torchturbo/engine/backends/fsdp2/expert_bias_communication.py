"""FSDP2 communication adapter for optimizer-level expert bias feedback."""

from __future__ import annotations

import torch
import torch.distributed as dist

from torchturbo.engine.optimizers.expert_bias import ExpertBiasCommunication


class FSDP2ExpertBiasCommunication(ExpertBiasCommunication):
    """Reduce expert feedback on the FSDP2 world mesh.

    FSDP2 owns the process-group choice. The optimizer finalizer only sees the
    small backend-neutral ``ExpertBiasCommunication`` protocol.
    """

    def __init__(self, group: dist.ProcessGroup | None) -> None:
        self._group = group

    def all_reduce_max(self, tensor: torch.Tensor) -> None:
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=self._group)

    def all_reduce_sum(self, tensor: torch.Tensor) -> None:
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self._group)
