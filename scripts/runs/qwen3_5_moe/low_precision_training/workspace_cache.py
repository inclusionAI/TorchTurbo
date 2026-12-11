"""Release unused cache only when native optimizer staging needs it."""
from typing import Any

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from torchturbo.engine.backends.fsdp2.optimizers.adamw import AdamWSwapMixin, DeviceWorkspace


class WorkspaceCacheSchedule(TrainerCallback):
    def __init__(self) -> None:
        self.optimizer: Any = None
        self.required = 0

    def on_train_begin(self, args: Any, state: Any, control: Any, optimizer: Any = None, **kwargs: Any) -> None:
        from accelerate.optimizer import AcceleratedOptimizer

        while isinstance(optimizer, AcceleratedOptimizer):
            optimizer = optimizer.optimizer
        if not isinstance(optimizer, AdamWSwapMixin) or optimizer.optimizer_memory_fraction <= 0:
            return
        self.optimizer = optimizer
        required = 0
        for values in optimizer.param_to_cpu_states_map.values():
            first, second = (values[key] for key in optimizer.state_keys)
            size = DeviceWorkspace.align(first.numel() * first.element_size())
            required = max(required, size + second.numel() * second.element_size())
        value = torch.tensor([required], device=torch.device("npu", torch.npu.current_device()), dtype=torch.int64)
        if dist.is_initialized():
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        self.required = int(value.item())

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.optimizer is None:
            return
        free, _ = torch.npu.mem_get_info()
        cached = torch.npu.memory_reserved() - torch.npu.memory_allocated()
        if int(free * self.optimizer.optimizer_memory_fraction) < self.required and cached > 0:
            torch.npu.empty_cache()
