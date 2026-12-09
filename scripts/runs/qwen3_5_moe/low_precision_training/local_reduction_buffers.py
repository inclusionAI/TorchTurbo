"""Reuse the identity FSDP reduction buffer through its communication interface."""
from __future__ import annotations

import threading
from typing import Any
import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_api import ReduceScatter
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultReduceScatter


class IdentityReductionAllocation(ReduceScatter):
    """Alias equal input/output buffers for a single-rank native reduction."""

    def __init__(self, original: Any) -> None:
        self.original = original
        self.pending: dict[int, torch.Tensor] = {}
        self.counters = dict(input_allocations=0, reused_outputs=0,
                             saved_output_bytes=0, shape_fallbacks=0)

    def allocate(self, size: Any, *, dtype: torch.dtype,
                 device: torch.device) -> torch.Tensor:
        thread = threading.get_ident()
        previous = self.pending.pop(thread, None)
        if previous is None:
            result = self.original.allocate(size, dtype=dtype, device=device)
            self.pending[thread] = result
            self.counters["input_allocations"] += 1
            return result
        if (tuple(previous.shape) != tuple(size)
                or previous.dtype != dtype or previous.device != device):
            self.counters["shape_fallbacks"] += 1
            return self.original.allocate(size, dtype=dtype, device=device)
        # Native post-reduction work runs on this stream. Keep that usage visible
        # to the allocator even when a later dtype conversion drops this tensor.
        previous.record_stream(torch.npu.current_stream(device))
        self.counters["reused_outputs"] += 1
        self.counters["saved_output_bytes"] += previous.numel() * previous.element_size()
        return previous

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.original(*args, **kwargs)


class LocalReductionBufferSchedule:
    """Apply only to native NPU/FSDP identity reductions; retain native math."""

    def __init__(self) -> None:
        self.entries: list[tuple[Any, Any, IdentityReductionAllocation]] = []

    def install(self, model: torch.nn.Module) -> list[dict[str, Any]]:
        if not torch.__version__.startswith("2.11."):
            return []
        rows = []
        seen = set()
        for name, module in model.named_modules():
            if not isinstance(module, FSDPModule):
                continue
            group = module._get_fsdp_state()._fsdp_param_group
            if group is None or id(group) in seen:
                continue
            seen.add(id(group))
            if (group.device.type != "npu"
                    or type(group.mesh_info).__name__ != "FSDPMeshInfo"
                    or group._reduce_scatter_process_group.size() != 1
                    or type(group._reduce_scatter_comm) is not DefaultReduceScatter
                    or group._all_reduce_hook is not None
                    or group.gradient_divide_factor is not None
                    or any(parameter.offload_to_cpu for parameter in group.fsdp_params)):
                continue
            original = group._reduce_scatter_comm
            replacement = IdentityReductionAllocation(original)
            module.set_custom_reduce_scatter(replacement)
            self.entries.append((module, original, replacement))
            rows.append(dict(module=name, group_size=1, native_math_unchanged=True))
        return rows

    def counters(self) -> dict[str, int]:
        result = dict(groups=len(self.entries), input_allocations=0,
                      reused_outputs=0, saved_output_bytes=0,
                      shape_fallbacks=0, pending_allocations=0)
        for _, _, comm in self.entries:
            for name, value in comm.counters.items():
                result[name] += value
            result["pending_allocations"] += len(comm.pending)
        return result

    def remove(self) -> None:
        for module, original, comm in self.entries:
            if module._get_fsdp_state()._fsdp_param_group._reduce_scatter_comm is comm:
                module.set_custom_reduce_scatter(original)
            comm.pending.clear()
        self.entries.clear()
