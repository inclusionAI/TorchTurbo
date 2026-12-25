"""Reusable collectives backed by a :mod:`torch.distributed` process group."""

from __future__ import annotations

import torch
import torch.distributed as dist

__all__ = ["ProcessGroupCollectives"]


class ProcessGroupCollectives:
    """Perform in-place reductions on one selected process group.

    Backends choose the process group that matches their parallel topology.
    Higher-level components can use this adapter without depending on a
    particular backend or model.
    """

    def __init__(self, group: dist.ProcessGroup | None = None) -> None:
        self._group = group

    def all_reduce_sum(self, tensor: torch.Tensor) -> None:
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self._group)
