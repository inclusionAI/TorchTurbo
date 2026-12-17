"""Ascend Triton virtual-expert route planning provider."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...moe import VirtualExpertPlannerWorkspace
from ...registry import register_op


@register_op(
    op_name="plan_virtual_expert_routes",
    impl_name="npu_triton_plan_virtual_expert_routes",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuPlanVirtualExpertRoutes(OpImpl):
    def available(self) -> bool:
        if not self.device_runtime.shmem.available():
            return False
        try:
            from triton.language.extra.cann.extension import sort  # noqa: F401
        except (ImportError, OSError, AttributeError):
            return False
        return True

    def __call__(
        self,
        top_indices: torch.Tensor,
        *,
        workspace: VirtualExpertPlannerWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return device routes and the EP copy table in planner stream order."""
        if workspace.last_use is not None:
            torch.npu.current_stream().wait_event(workspace.last_use)
        ep_size, num_experts = workspace.gathered_counts.shape
        if ep_size == 1:
            copies = torch.full(
                (1, num_experts), -1, dtype=torch.int32, device=top_indices.device,
            )
            return top_indices.to(torch.int32), copies

        from ._kernels.virtual_expert_planner import launch_virtual_expert_planner

        virtual_experts, copies = launch_virtual_expert_planner(top_indices, workspace)
        workspace.last_use = torch.npu.Event()
        workspace.last_use.record(torch.npu.current_stream())
        return virtual_experts, copies
