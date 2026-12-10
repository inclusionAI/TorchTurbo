"""Single-FC SHMEM replica gradient reduction for native autograd."""

from __future__ import annotations

import torch
import torch.distributed as dist

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="virtual_expert_grad_reduce",
    impl_name="npu_shmem_virtual_expert_grad_reduce",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuShmemVirtualExpertGradReduce(OpImpl):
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
        grad_ptrs: torch.Tensor,
        replica_grad: torch.Tensor,
        context: torch.Tensor,
        *,
        ep_group: dist.ProcessGroup | None = None,
        grad_buffer: torch.Tensor,
        arena_offset: int = 0,
        buffer_handle: object,
        ptr_dtype: torch.dtype,
    ) -> None:
        """Publish this FC's replica gradients and add peer contributions to each owner."""
        from ._kernels.virtual_expert_weights import reduce_fc_gradients

        count = context.size(1)
        if (
            grad_ptrs.device != grad_buffer.device
            or grad_ptrs.dtype != ptr_dtype
            or grad_ptrs.size(0) != count
            or grad_ptrs.shape[1:] != replica_grad.shape[1:]
            or not grad_ptrs.is_contiguous()
        ):
            raise ValueError(
                "Owner gradients must be a contiguous native bank on the grad "
                "arena device with the addressed grad dtype/shape and local expert count."
            )
        if replica_grad.size(0) > count:
            raise ValueError("Replica gradients exceed the number of slots in the copy plan.")
        copies = context
        if copies.device != grad_buffer.device:
            copies = copies.to(device=grad_buffer.device)
        if not copies.is_contiguous():
            copies = copies.contiguous()
        rank = dist.get_rank(ep_group) if copies.shape[0] > 1 else 0
        stream = torch.npu.current_stream()
        copies.record_stream(stream)
        destination = grad_buffer[arena_offset:arena_offset + replica_grad.numel()]
        source = replica_grad.reshape(-1)
        # Callers may also supply rows that already alias this arena section.
        already_staged = (
            source.data_ptr() == destination.data_ptr() and source.device == destination.device
            and source.dtype == destination.dtype and source.shape == destination.shape
            and source.stride() == destination.stride()
        )
        if not already_staged:
            if replica_grad.device == grad_buffer.device:
                replica_grad.record_stream(stream)
            destination.copy_(source)
        grad_ptrs.record_stream(stream)
        buffer_handle.barrier()
        reduce_fc_gradients(
            grad_ptrs, grad_buffer, copies, buffer_handle.buffer_ptrs_dev, rank, arena_offset,
            elements=replica_grad.shape[1:].numel(), dtype=ptr_dtype,
        )
        buffer_handle.barrier()
