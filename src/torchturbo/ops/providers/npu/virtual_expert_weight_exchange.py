"""Push native expert weights into peer replica slots through Ascend SHMEM."""

from __future__ import annotations

import torch
import torch.distributed as dist

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="virtual_expert_weight_exchange",
    impl_name="npu_shmem_virtual_expert_weight_exchange",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuShmemVirtualExpertWeightExchange(OpImpl):
    def available(self) -> bool:
        if not self.device_runtime.shmem.available():
            return False
        try:
            import triton  # noqa: F401
        except (ImportError, OSError, AttributeError):
            return False
        return True

    def __call__(
        self,
        fc1_ptrs: torch.Tensor,
        fc2_ptrs: torch.Tensor,
        context: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup | None = None,
        out: tuple[torch.Tensor, torch.Tensor],
        buffer_handle: object,
        ptr_dtype: torch.dtype,
    ) -> None:
        from ._kernels.virtual_expert_weights import check_expert_pointer_row, push_weights

        count = context.size(1)
        if fc1_ptrs.device != fc2_ptrs.device:
            raise ValueError("FC1 and FC2 pointer rows must be on the same device.")
        for row, slots in zip((fc1_ptrs, fc2_ptrs), out, strict=True):
            check_expert_pointer_row(row, count, slots.device)
            if slots.dtype != ptr_dtype or slots.size(0) != count:
                raise ValueError("SHMEM slots must match the addressed weight dtype and local expert count.")

        copies = context.to(device=fc1_ptrs.device).contiguous()
        rank = dist.get_rank(ep_group) if copies.size(0) > 1 else 0
        stream = torch.npu.current_stream()
        copies.record_stream(stream)
        fc1_ptrs.record_stream(stream)
        fc2_ptrs.record_stream(stream)
        buffer_handle.barrier()
        push_weights(
            fc1_ptrs, fc2_ptrs, copies, buffer_handle.buffer_ptrs_dev, rank,
            elements=tuple(slots.shape[1:].numel() for slots in out), dtype=ptr_dtype,
        )
        buffer_handle.barrier()
