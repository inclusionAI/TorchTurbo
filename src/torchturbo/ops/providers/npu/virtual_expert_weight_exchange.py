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
        """Push both FCs' native weight banks into peer replica slots."""
        from ._kernels.virtual_expert_weights import push_weights

        count = context.size(1)
        for bank, slots in zip((fc1_ptrs, fc2_ptrs), out, strict=True):
            if (
                bank.dtype != ptr_dtype
                or bank.device != slots.device
                or bank.size(0) != count
                or bank.shape[1:] != slots.shape[1:]
                or not bank.is_contiguous()
            ):
                raise ValueError(
                    "Weight banks must be contiguous, on the slot device, and "
                    "match the slot dtype/shape and local expert count."
                )

        copies = context
        if copies.device != out[0].device:
            copies = copies.to(device=out[0].device)
        if not copies.is_contiguous():
            copies = copies.contiguous()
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
