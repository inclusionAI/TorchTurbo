"""AdamW construction and optimizer-state CPU offload for FSDP2."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from itertools import chain, groupby
import os
from typing import Any, Union

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

from .....logging import get_logger
from .....runtime import DeviceRuntime, TurboDevice
from ....optimizers.plan import ParamGroup
from ..config import CPUOffloadConfig, CPUOffloadMode
from .state import wrap_cpu_state

__all__ = [
    "AdamWSwap",
    "SelectiveHybridAdamW",
    "prepare_fsdp_adamw_optimizer",
]

logger = get_logger(__name__)


def prepare_fsdp_adamw_optimizer(
    groups: Sequence[ParamGroup],
    optimizer_kwargs: Mapping[str, Any],
    *,
    device_runtime: DeviceRuntime,
    cpu_offload: CPUOffloadConfig,
    split_param_groups: Callable[
        [Sequence[Mapping[str, Any]]],
        list[dict[str, Any]],
    ],
) -> Optimizer:
    """Build native AdamW, or AdamWSwap under optimizer-state offload.

    Native AdamW plans and the Muon fallback both use this function, so they
    apply the same offload policy and FSDP topology split.
    """
    param_groups = split_param_groups(
        tuple(group.get_optimizer_param_group() for group in groups)
    )
    options = dict(optimizer_kwargs)
    if cpu_offload.enabled and cpu_offload.mode is CPUOffloadMode.OPTIMIZER:
        # AdamWSwap always runs the fused kernel and has no fused option.
        options.pop("fused", None)
        return AdamWSwap(
            param_groups,
            **options,
            device_runtime=device_runtime,
            optimizer_memory_fraction=cpu_offload.optimizer_memory_fraction,
            param_names={
                param: name
                for group in groups
                for name, param in group.params_by_fqn.items()
            },
        )
    if cpu_offload.enabled and cpu_offload.mode is CPUOffloadMode.SELECTIVE_HYBRID:
        options.pop("fused", None)
        return SelectiveHybridAdamW(
            param_groups,
            **options,
            device_runtime=device_runtime,
            offload_ratio=cpu_offload.offload_ratio,
            cpu_adam_threads=cpu_offload.cpu_adam_threads,
            offload_grads=cpu_offload.offload_grads,
            param_names={
                param: name
                for group in groups
                for name, param in group.params_by_fqn.items()
            },
        )
    return torch.optim.AdamW(param_groups, **options)


class DeviceWorkspace:
    """Byte-backed temporary device storage that yields typed tensor views."""

    _ALIGNMENT_BYTES = 16

    def __init__(
        self,
        device_runtime: DeviceRuntime,
        memory_fraction: float,
    ) -> None:
        """Reserve temporary device storage from currently free memory."""
        self._storage: torch.Tensor | None = None
        if device_runtime.turbo_device is TurboDevice.CPU:
            return

        device = device_runtime.device
        free_memory, _ = device_runtime.memory_info()
        capacity = int(free_memory * memory_fraction)
        capacity = self._reduce_capacity_to_minimum(capacity, device)
        if capacity < self._ALIGNMENT_BYTES:
            raise RuntimeError(
                f"workspace capacity {capacity} bytes is too small "
                f"(memory_fraction={memory_fraction}); increase "
                "optimizer_memory_fraction or reduce device memory usage"
            )
        self._storage = torch.empty(capacity, dtype=torch.uint8, device=device)
        logger.info_rank0(
            "FSDP2 workspace reserved: device=%s, capacity=%d MiB, "
            "memory_fraction=%.3f",
            device.type,
            capacity // (1024 * 1024),
            memory_fraction,
        )

    @staticmethod
    def _reduce_capacity_to_minimum(capacity: int, device: torch.device) -> int:
        if not (dist.is_available() and dist.is_initialized()):
            return capacity

        capacity_tensor = torch.tensor([capacity], dtype=torch.int64, device=device)
        dist.all_reduce(
            capacity_tensor,
            op=dist.ReduceOp.MIN,
            group=dist.group.WORLD,
        )
        return int(capacity_tensor.item())

    @property
    def is_available(self) -> bool:
        return self._storage is not None

    def _require_storage(self) -> torch.Tensor:
        if self._storage is None:
            raise RuntimeError("workspace is unavailable")
        return self._storage

    @property
    def device(self) -> torch.device:
        return self._require_storage().device

    @property
    def capacity_bytes(self) -> int:
        return self._require_storage().numel()

    @classmethod
    def align(cls, offset: int) -> int:
        alignment = cls._ALIGNMENT_BYTES
        return (offset + alignment - 1) // alignment * alignment

    def view_like(self, offset: int, tensor: torch.Tensor) -> torch.Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        if offset % tensor.element_size() != 0:
            raise ValueError("workspace offset is not aligned for tensor dtype")
        if offset + nbytes > self.capacity_bytes:
            raise RuntimeError("workspace capacity exceeded")
        raw = self._require_storage().narrow(0, offset, nbytes)
        return raw.view(tensor.dtype).view(tensor.shape)


class AdamWSwapMixin:
    """Run AdamW with CPU-resident optimizer state."""

    state_keys = ("exp_avg", "exp_avg_sq")

    def __init__(
        self,
        device_runtime: DeviceRuntime,
        optimizer_memory_fraction: float,
        param_names: Mapping[torch.Tensor, str] | None = None,
    ) -> None:
        self.device_runtime = device_runtime
        self.optimizer_memory_fraction = optimizer_memory_fraction
        self.param_to_name_map = (
            dict(param_names) if param_names is not None else {}
        )
        self.param_to_cpu_states_map = {}
        self.param_to_step_map = {}
        self.param_to_state_bytes_map = {}
        self.workspace: DeviceWorkspace | None = None
        self._workspace_adamw_logged = False
        self._checkpoint_meshes: dict[DeviceMesh, DeviceMesh] = {}
        if self.optimizer_memory_fraction == 0:
            # torchrun defaults OMP_NUM_THREADS to 1; set per-rank CPU threads
            # so host torch._fused_adamw_ runs across multiple cores.
            cpu_count = os.cpu_count() or 1
            local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
            cpus_per_rank = max(1, cpu_count // local_world_size)
            torch.set_num_threads(1 << (cpus_per_rank.bit_length() - 1))
        self._opt_states_initialization()

    def _acquire_workspace(self) -> DeviceWorkspace | None:
        """Allocate the per-step workspace for AdamW state staging."""
        self.release_workspace()
        self.device_runtime.synchronize()
        workspace = DeviceWorkspace(
            self.device_runtime,
            self.optimizer_memory_fraction,
        )
        self.workspace = workspace if workspace.is_available else None
        return self.workspace

    def release_workspace(self) -> None:
        """Synchronize and release the workspace."""
        if self.workspace is None:
            return
        self.device_runtime.synchronize()
        capacity_mib = self.workspace.capacity_bytes // (1024 * 1024)
        self.workspace = None
        logger.info_rank0(
            "FSDP2 workspace released: capacity=%d MiB",
            capacity_mib,
        )

    def _opt_states_initialization(self) -> None:
        """Zero the swap state and publish it under ``self.state``, to avoid
        the helper faking a zero-grad / lr-0 ``step()``, which would decay the
        CPU moments and bump the step counters on every checkpoint save/load.
        """
        for group in self.param_groups:
            for param in group["params"]:
                local_param = param.to_local() if isinstance(param, DTensor) else param
                cpu_state = {
                    key: torch.empty_like(
                        local_param,
                        device="cpu",
                        pin_memory=self.optimizer_memory_fraction > 0,
                    ).zero_()
                    for key in self.state_keys
                }
                step = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=(
                        "cpu"
                        if self.optimizer_memory_fraction == 0
                        else local_param.device
                    ),
                )
                state = {"step": step, **cpu_state}
                self.state[param] = state
                self.param_to_cpu_states_map[param] = state
                self.param_to_step_map[param] = step
                self.param_to_state_bytes_map[param] = sum(
                    tensor.untyped_storage().nbytes() for tensor in cpu_state.values()
                )

    def _run_adamw(
        self,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        states: list[dict[str, torch.Tensor]],
        steps: list[torch.Tensor],
        group: dict,
    ) -> None:
        for step in steps:
            step.add_(1)
        beta1, beta2 = group["betas"]
        torch._fused_adamw_(
            params,
            grads,
            [state["exp_avg"] for state in states],
            [state["exp_avg_sq"] for state in states],
            [],
            steps,
            lr=group["lr"],
            beta1=beta1,
            beta2=beta2,
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            amsgrad=False,
            maximize=group["maximize"],
        )

    def _step_on_device(self, params_with_groups) -> None:
        if self._acquire_workspace() is None:
            raise RuntimeError(
                "workspace is unavailable; AdamW device update requires a "
                "CUDA/NPU runtime"
            )
        self._ensure_workspace_capacity(params_with_groups)
        self._step_on_device_workspace(params_with_groups)

    def _ensure_workspace_capacity(self, params_with_groups) -> None:
        assert self.workspace is not None
        error = self._workspace_capacity_error(params_with_groups)
        if not (dist.is_available() and dist.is_initialized()):
            if error is not None:
                raise RuntimeError(error)
            return

        status = torch.tensor(
            [error is None], dtype=torch.int64, device=self.workspace.device
        )
        dist.all_reduce(
            status,
            op=dist.ReduceOp.MIN,
            group=dist.group.WORLD,
        )
        if int(status.item()) == 1:
            return

        if error is not None:
            raise RuntimeError(error)
        raise RuntimeError(
            "Per-step workspace capacity validation failed on another rank"
        )

    def _workspace_capacity_error(self, params_with_groups) -> str | None:
        if not params_with_groups:
            return None

        param, _ = max(
            params_with_groups,
            key=lambda item: self.param_to_state_bytes_map[item[0]],
        )
        if self._workspace_state_fits(self.param_to_cpu_states_map[param]):
            return None

        state_bytes = self.param_to_state_bytes_map[param]
        return (
            f"optimizer state for parameter '{self._parameter_name(param)}' "
            "does not fit in the per-step workspace "
            f"({state_bytes} bytes required per state pair, "
            f"workspace={self.workspace.capacity_bytes} bytes)"
        )

    def _parameter_name(self, param: torch.Tensor) -> str:
        return self.param_to_name_map.get(param, "<unnamed parameter>")

    def _wrap_checkpoint_tensor(
        self, tensor: torch.Tensor, param: torch.Tensor
    ) -> torch.Tensor:
        return wrap_cpu_state(tensor, param, self._checkpoint_meshes)

    def _workspace_state_fits(self, state: dict[str, torch.Tensor]) -> bool:
        assert self.workspace is not None
        second_base = self.workspace.align(self.workspace.capacity_bytes // 2)
        capacities = (second_base, self.workspace.capacity_bytes - second_base)
        return all(
            state[key].numel() * state[key].element_size() <= capacity
            for key, capacity in zip(self.state_keys, capacities)
        )

    def _stage_workspace_batch(self, params_with_groups, index: int):
        assert self.workspace is not None
        first_key, second_key = self.state_keys
        second_base = self.workspace.align(self.workspace.capacity_bytes // 2)
        first_capacity = second_base
        second_capacity = self.workspace.capacity_bytes - second_base
        if first_capacity <= 0 or second_capacity <= 0:
            return [], index

        first_offset = 0
        second_offset = 0
        entries = []
        while index < len(params_with_groups):
            param, group = params_with_groups[index]
            cpu_state = self.param_to_cpu_states_map[param]
            first_offset = self.workspace.align(first_offset)
            second_offset = self.workspace.align(second_offset)
            first_size = (
                cpu_state[first_key].numel() * cpu_state[first_key].element_size()
            )
            second_size = (
                cpu_state[second_key].numel() * cpu_state[second_key].element_size()
            )
            if (
                first_offset + first_size > first_capacity
                or second_offset + second_size > second_capacity
            ):
                break

            state = {
                first_key: self.workspace.view_like(first_offset, cpu_state[first_key]),
                second_key: self.workspace.view_like(
                    second_base + second_offset, cpu_state[second_key]
                ),
            }
            entries.append((param, group, state))
            first_offset += first_size
            second_offset += second_size
            index += 1
        return entries, index

    def _step_device_entries(self, entries) -> None:
        for _, group_entries in groupby(entries, key=lambda entry: id(entry[1])):
            batch = list(group_entries)
            group = batch[0][1]
            params = [
                param.to_local() if isinstance(param, DTensor) else param
                for param, _, _ in batch
            ]
            grads = [
                param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
                for param, _, _ in batch
            ]
            self._run_adamw(
                params,
                grads,
                [state for _, _, state in batch],
                [self.param_to_step_map[param] for param, _, _ in batch],
                group,
            )

    def _step_on_device_workspace(self, params_with_groups) -> None:
        """Run AdamW with reusable state views from the fixed workspace slab."""
        assert self.workspace is not None

        index = 0
        if not self._workspace_adamw_logged:
            logger.info_rank0(
                "FSDP2 workspace: AdamW is using a %d MiB slab for %d parameters",
                self.workspace.capacity_bytes // (1024 * 1024),
                len(params_with_groups),
            )
            self._workspace_adamw_logged = True
        while index < len(params_with_groups):
            entries, next_index = self._stage_workspace_batch(
                params_with_groups, index
            )
            if not entries:
                param = params_with_groups[index][0]
                state_bytes = self.param_to_state_bytes_map[param]
                raise RuntimeError(
                    "optimizer state for parameter "
                    f"'{self._parameter_name(param)}' does not fit in the "
                    "per-step workspace "
                    f"({state_bytes} bytes required per state pair, "
                    f"workspace={self.workspace.capacity_bytes} bytes)"
                )

            for param, _, state in entries:
                for key in self.state_keys:
                    state[key].copy_(
                        self.param_to_cpu_states_map[param][key], non_blocking=True
                    )
            self.device_runtime.synchronize()

            self._step_device_entries(entries)

            for param, _, state in entries:
                for key in self.state_keys:
                    self.param_to_cpu_states_map[param][key].copy_(
                        state[key], non_blocking=True
                    )
            self.device_runtime.synchronize()
            index = next_index

    def _step_on_host(self, params_with_groups) -> None:
        for _, group_entries in groupby(
            params_with_groups, key=lambda entry: id(entry[1])
        ):
            batch = list(group_entries)
            group = batch[0][1]
            local_params = [
                param.to_local() if isinstance(param, DTensor) else param
                for param, _ in batch
            ]
            local_grads = [
                param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
                for param, _ in batch
            ]
            cpu_params = [
                torch.empty_like(param, device="cpu", pin_memory=True)
                for param in local_params
            ]
            cpu_grads = [
                torch.empty_like(grad, device="cpu", pin_memory=True)
                for grad in local_grads
            ]
            for cpu_param, local_param in zip(cpu_params, local_params):
                cpu_param.copy_(local_param.detach())
            for cpu_grad, local_grad in zip(cpu_grads, local_grads):
                cpu_grad.copy_(local_grad)
            self._run_adamw(
                cpu_params,
                cpu_grads,
                [self.param_to_cpu_states_map[param] for param, _ in batch],
                [self.param_to_step_map[param] for param, _ in batch],
                group,
            )
            for local_param, cpu_param in zip(local_params, cpu_params):
                local_param.copy_(cpu_param)


class AdamWSwap(torch.optim.AdamW, AdamWSwapMixin):
    """Fused AdamW that keeps optimizer state on CPU between steps."""

    def __init__(
        self,
        params,
        lr: Union[float, Tensor] = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        *,
        maximize: bool = False,
        device_runtime: DeviceRuntime,
        optimizer_memory_fraction: float,
        param_names: Mapping[torch.Tensor, str] | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            foreach=False,
            maximize=maximize,
            capturable=False,
            differentiable=False,
            fused=True,
        )
        # Let GradScaler unscale and check overflow before the low-level fused call.
        self._step_supports_amp_scaling = False
        AdamWSwapMixin.__init__(
            self, device_runtime, optimizer_memory_fraction, param_names
        )

    def state_dict(self, *args, **kwargs):
        """Return a standard AdamW-format checkpoint view of the swap state.

        Sharded moments are wrapped in metadata-only CPU DTensors while the
        state and param_groups keys remain standard packed integer IDs.
        """
        state_dict = super().state_dict(*args, **kwargs)
        params = chain.from_iterable(group["params"] for group in self.param_groups)
        for (param_id, entry), param in zip(state_dict["state"].items(), params):
            checkpoint_entry = dict(entry)
            for key in self.state_keys:
                checkpoint_entry[key] = self._wrap_checkpoint_tensor(
                    entry[key], param
                )
            state_dict["state"][param_id] = checkpoint_entry
        return state_dict

    def load_state_dict(self, state_dict):
        """Restore swap state from a standard AdamW-format state dict.

        Unlike the base implementation, the loaded tensors are copied into the
        existing buffers instead of being adopted.
        """
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            replacement = hook(self, state_dict)
            if replacement is not None:
                state_dict = replacement
        saved_groups = state_dict["param_groups"]
        groups = self.param_groups
        if len(groups) != len(saved_groups):
            raise ValueError(
                f"loaded state dict has {len(saved_groups)} parameter groups; "
                f"optimizer has {len(groups)}"
            )
        if [len(group["params"]) for group in groups] != [
            len(group["params"]) for group in saved_groups
        ]:
            raise ValueError(
                "loaded state dict has a different number of parameters per "
                "group than the optimizer"
            )

        for group, saved in zip(groups, saved_groups):
            for key, value in saved.items():
                if key != "params":
                    group[key] = value

        current_params = [p for group in groups for p in group["params"]]
        saved_ids = [p for group in saved_groups for p in group["params"]]
        param_map = dict(zip(saved_ids, current_params))

        for saved_id, saved_state in state_dict["state"].items():
            param = param_map.get(saved_id)
            if param is None:
                raise ValueError(
                    "loaded state dict contains state for unknown parameter "
                    f"id {saved_id!r}"
                )
            cpu_state = self.param_to_cpu_states_map.get(param)
            if cpu_state is None:
                raise ValueError(
                    "loaded state dict contains state for a parameter without "
                    "swap state"
                )
            for key, value in saved_state.items():
                if isinstance(value, DTensor):
                    value = value.to_local()
                if key == "step":
                    step = self.param_to_step_map[param]
                    if not torch.is_tensor(value):
                        value = torch.tensor(value)
                    self._validate_state_shape(param, key, value, step)
                    step.copy_(value)
                elif key in self.state_keys:
                    self._validate_state_shape(param, key, value, cpu_state[key])
                    cpu_state[key].copy_(value)
                # Other keys (e.g. amsgrad ``max_exp_avg_sq``) have no swap
                # counterpart and are ignored.
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)

    def _validate_state_shape(
        self,
        param: torch.Tensor,
        key: str,
        value: torch.Tensor,
        destination: torch.Tensor,
    ) -> None:
        if value.shape != destination.shape:
            raise ValueError(
                f"loaded optimizer state '{key}' for parameter "
                f"'{self._parameter_name(param)}' has shape "
                f"{tuple(value.shape)}, expected {tuple(destination.shape)}"
            )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        try:
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            params_with_groups = [
                (param, group)
                for group in self.param_groups
                for param in group["params"]
                if param.grad is not None
            ]
            if self.optimizer_memory_fraction == 0:
                self._step_on_host(params_with_groups)
            else:
                self._step_on_device(params_with_groups)
        finally:
            self.release_workspace()
        return loss

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True):
        """Release a stale workspace when AMP skips the optimizer update."""
        self.release_workspace()
        return super().zero_grad(set_to_none=set_to_none)


_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def _layer_priority_key(fqn: str, local_param: torch.Tensor) -> tuple[int, int, int, str]:
    """Prioritize large deepest-layer routed expert tensors for maximum forward/backward overlap."""
    nbytes = local_param.numel() * local_param.element_size()
    is_large_expert = 1 if (nbytes >= 32 * 1024 * 1024 and ("experts" in fqn or local_param.ndim >= 3)) else 0
    m = _LAYER_INDEX_RE.search(fqn)
    layer_idx = int(m.group(1)) if m is not None else -1
    return (is_large_expert, layer_idx, nbytes, fqn)


class SelectiveHybridAdamW(torch.optim.AdamW):
    """Selective hybrid GPU/CPU AdamW with overlapped async gradient offload & CPU step.

    Keeps ``(1 - offload_ratio)`` of parameter optimizer states resident on GPU
    for fast ``torch._fused_adamw_``, while offloading the selected deepest
    (typically MoE expert) parameters' optimizer states—and optionally their
    FP32 gradients during backward—to pinned CPU memory.

    During backward, selected gradients are asynchronously copied D2H on a
    dedicated CUDA stream and released immediately from GPU memory while
    earlier layers finish backward. During ``step()``, GPU ``_fused_adamw_``
    updates GPU-resident parameters while a background thread runs CPU
    ``_fused_adamw_`` + async H2D writeback for the deepest offloaded layers,
    overlapping cleanly with the next step's forward pass through earlier
    layers before a ``forward_pre_hook`` synchronizes prior to FSDP unshard.
    """

    state_keys = ("exp_avg", "exp_avg_sq")

    def __init__(
        self,
        params,
        lr: Union[float, Tensor] = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        *,
        maximize: bool = False,
        device_runtime: DeviceRuntime,
        offload_ratio: float = 0.2,
        cpu_adam_threads: int = 16,
        offload_grads: bool = True,
        param_names: Mapping[torch.Tensor, str] | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=False,
            foreach=False,
            maximize=maximize,
            capturable=False,
            differentiable=False,
            fused=True,
        )
        self._step_supports_amp_scaling = False
        self.device_runtime = device_runtime
        self.offload_ratio = float(offload_ratio)
        self.cpu_adam_threads = int(cpu_adam_threads)
        self.offload_grads = bool(offload_grads)
        self.param_to_name_map = dict(param_names) if param_names is not None else {}
        self._checkpoint_meshes: dict[DeviceMesh, DeviceMesh] = {}

        all_params: list[tuple[torch.Tensor, dict[str, Any], int, str]] = []
        total_bytes = 0
        for group in self.param_groups:
            for p in group["params"]:
                lp = p.to_local() if isinstance(p, DTensor) else p
                nb = lp.numel() * lp.element_size()
                total_bytes += nb
                all_params.append((p, group, nb, self.param_to_name_map.get(p, "")))

        ranked = sorted(
            all_params,
            key=lambda item: _layer_priority_key(
                item[3],
                item[0].to_local() if isinstance(item[0], DTensor) else item[0],
            ),
            reverse=True,
        )
        target_bytes = int(total_bytes * self.offload_ratio)
        selected: list[tuple[torch.Tensor, dict[str, Any]]] = []
        selected_bytes = 0
        for p, group, nb, _ in ranked:
            if selected_bytes >= target_bytes and selected:
                break
            selected.append((p, group))
            selected_bytes += nb

        self._offload_params: list[tuple[torch.Tensor, dict[str, Any]]] = selected
        self._offload_param_set: set[torch.Tensor] = {p for p, _ in selected}
        self._gpu_params: list[tuple[torch.Tensor, dict[str, Any]]] = [
            (p, group)
            for group in self.param_groups
            for p in group["params"]
            if p not in self._offload_param_set
        ]

        self._cpu_params: dict[torch.Tensor, torch.Tensor] = {}
        self._cpu_grads: dict[torch.Tensor, torch.Tensor] = {}
        self._cpu_states: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        self._offload_has_grad: dict[torch.Tensor, bool] = {}
        self._offload_grad_sq: dict[torch.Tensor, torch.Tensor | None] = {}
        self._cpu_params_synced = False
        self._clip_coef = 1.0
        self._moe_grad_scale = 1.0

        use_pin = device_runtime.turbo_device is TurboDevice.CUDA
        cpu_bytes = 0
        for p, _ in self._offload_params:
            lp = p.to_local() if isinstance(p, DTensor) else p
            cpu_p = torch.empty_like(lp, device="cpu", pin_memory=use_pin)
            cpu_g = torch.empty_like(lp, device="cpu", pin_memory=use_pin)
            exp_avg = torch.zeros_like(lp, device="cpu", pin_memory=use_pin)
            exp_avg_sq = torch.zeros_like(lp, device="cpu", pin_memory=use_pin)
            step = torch.zeros((), dtype=torch.float32, device="cpu")
            self._cpu_params[p] = cpu_p
            self._cpu_grads[p] = cpu_g
            state = {"step": step, "exp_avg": exp_avg, "exp_avg_sq": exp_avg_sq}
            self._cpu_states[p] = state
            self.state[p] = state
            self._offload_has_grad[p] = False
            self._offload_grad_sq[p] = None
            cpu_bytes += 4 * (lp.numel() * lp.element_size())

        self.offloaded_param_bytes = selected_bytes
        self.offloaded_cpu_bytes = cpu_bytes
        self.total_param_bytes = total_bytes

        self._d2h_stream: torch.cuda.Stream | None = None
        self._h2d_stream: torch.cuda.Stream | None = None
        if use_pin:
            self._d2h_stream = torch.cuda.Stream(device=device_runtime.device)
            self._h2d_stream = torch.cuda.Stream(device=device_runtime.device)

        self._async_cpu_step = bool(offload_grads and use_pin)
        self._pending_thread: threading.Thread | None = None
        self._pending_exc: BaseException | None = None
        self._pending_done = threading.Event()
        self._pending_done.set()

        self.last_d2h_wait_ms = 0.0
        self.last_cpu_adam_ms = 0.0
        self.last_h2d_wait_ms = 0.0
        self.last_step_total_ms = 0.0
        self.last_forward_wait_ms = 0.0

        logger.info_rank0(
            "SelectiveHybridAdamW initialized: offloaded %d/%d params "
            "(%.2f / %.2f GiB = %.1f%%), offload_grads=%s, async_cpu_step=%s, "
            "cpu_threads=%d, pinned_cpu_ram=%.2f GiB/rank",
            len(self._offload_params),
            len(all_params),
            selected_bytes / (1024**3),
            total_bytes / (1024**3),
            100.0 * selected_bytes / max(total_bytes, 1),
            self.offload_grads,
            self._async_cpu_step,
            self.cpu_adam_threads,
            cpu_bytes / (1024**3),
        )

    def get_offloaded_param_set(self) -> set[torch.Tensor]:
        return self._offload_param_set

    def wait_pending_cpu_step(self) -> None:
        """Wait for any asynchronous CPU AdamW + H2D parameter writeback to finish."""
        if self._pending_done.is_set() and self._pending_thread is None:
            return
        t0 = time.perf_counter()
        self._pending_done.wait()
        if self._pending_thread is not None:
            self._pending_thread.join()
            self._pending_thread = None
        if self._h2d_stream is not None:
            torch.cuda.current_stream(self.device_runtime.device).wait_stream(
                self._h2d_stream
            )
        self.last_forward_wait_ms = (time.perf_counter() - t0) * 1000.0
        self._wait_count = getattr(self, "_wait_count", 0) + 1
        if self._wait_count in (5, 15):
            logger.info_rank0(
                "SelectiveHybridAdamW step=%d telemetry: d2h_wait=%.1fms cpu_adam=%.1fms fwd_wait=%.1fms step_launch=%.1fms",
                self._wait_count,
                self.last_d2h_wait_ms,
                self.last_cpu_adam_ms,
                self.last_forward_wait_ms,
                self.last_step_total_ms,
            )
        if self._pending_exc is not None:
            exc = self._pending_exc
            self._pending_exc = None
            raise exc

    def _sync_cpu_params_if_needed(self) -> None:
        if self._cpu_params_synced:
            return
        for p, _ in self._offload_params:
            lp = p.to_local() if isinstance(p, DTensor) else p
            self._cpu_params[p].copy_(lp.detach())
        self._cpu_params_synced = True

    @torch.no_grad()
    def drain_ready_grads(self) -> None:
        """Asynchronously offload any ready gradients for selected parameters."""
        if not self.offload_grads:
            return
        ready = [p for p, _ in self._offload_params if p.grad is not None]
        if not ready:
            return
        self.wait_pending_cpu_step()
        d2h = self._d2h_stream
        cur_stream = (
            torch.cuda.current_stream(self.device_runtime.device)
            if d2h is not None
            else None
        )
        if d2h is not None:
            d2h.wait_stream(cur_stream)
        for p in ready:
            grad = p.grad
            if grad is None:
                continue
            g_local = grad.to_local() if isinstance(grad, DTensor) else grad
            if not self._offload_has_grad[p]:
                self._offload_grad_sq[p] = g_local.float().pow(2).sum()
                if d2h is not None and g_local.is_cuda:
                    with torch.cuda.stream(d2h):
                        self._cpu_grads[p].copy_(g_local, non_blocking=True)
                    g_local.record_stream(d2h)
                else:
                    self._cpu_grads[p].copy_(g_local)
                self._offload_has_grad[p] = True
            else:
                if d2h is not None:
                    d2h.synchronize()
                self._cpu_grads[p].add_(g_local.to("cpu"))
                self._offload_grad_sq[p] = None
            p.grad = None

    @torch.no_grad()
    def get_offloaded_grad_norms(
        self,
        *,
        edp_mesh: DeviceMesh | None,
        grad_scale: float,
        norm_type: float,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return (edp_local_norm, dp_local_norm) tensors on device for offloaded grads."""
        self.drain_ready_grads()
        edp_terms: list[torch.Tensor] = []
        dp_terms: list[torch.Tensor] = []
        device = self.device_runtime.device

        if norm_type == 2.0:
            for p, _ in self._offload_params:
                if not self._offload_has_grad[p]:
                    continue
                is_edp = (
                    edp_mesh is not None
                    and hasattr(p, "device_mesh")
                    and p.device_mesh == edp_mesh
                )
                sq = self._offload_grad_sq[p]
                if sq is None:
                    if self._d2h_stream is not None:
                        self._d2h_stream.synchronize()
                    sq = self._cpu_grads[p].float().pow(2).sum().to(device)
                if is_edp and grad_scale != 1.0:
                    sq = sq * (grad_scale * grad_scale)
                if is_edp:
                    edp_terms.append(sq)
                else:
                    dp_terms.append(sq)
            edp_norm = (
                torch.sqrt(torch.stack(edp_terms).sum()) if edp_terms else None
            )
            dp_norm = (
                torch.sqrt(torch.stack(dp_terms).sum()) if dp_terms else None
            )
            return edp_norm, dp_norm

        if self._d2h_stream is not None:
            self._d2h_stream.synchronize()
        for p, _ in self._offload_params:
            if not self._offload_has_grad[p]:
                continue
            is_edp = (
                edp_mesh is not None
                and hasattr(p, "device_mesh")
                and p.device_mesh == edp_mesh
            )
            g = self._cpu_grads[p].float()
            val = torch.linalg.vector_norm(g, norm_type)
            if is_edp and grad_scale != 1.0:
                val = val * abs(grad_scale)
            (edp_terms if is_edp else dp_terms).append(val.to(device))
        edp_norm = (
            torch.linalg.vector_norm(torch.stack(edp_terms), norm_type)
            if edp_terms
            else None
        )
        dp_norm = (
            torch.linalg.vector_norm(torch.stack(dp_terms), norm_type)
            if dp_terms
            else None
        )
        return edp_norm, dp_norm

    def set_offloaded_grad_scaling(
        self,
        *,
        edp_mesh: DeviceMesh | None,
        moe_grad_scale: float,
        clip_coef: float,
    ) -> None:
        self._edp_mesh = edp_mesh
        self._moe_grad_scale = float(moe_grad_scale)
        self._clip_coef = float(clip_coef)

    def _init_gpu_state_if_needed(self, p: torch.Tensor) -> dict[str, torch.Tensor]:
        state = self.state.get(p)
        if state is None or len(state) == 0:
            lp = p.to_local() if isinstance(p, DTensor) else p
            state = {
                "step": torch.zeros((), dtype=torch.float32, device=lp.device),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }
            self.state[p] = state
        return state

    @torch.no_grad()
    def _run_cpu_adamw_jobs(
        self,
        jobs: list[tuple[torch.Tensor, float, float, float, float, float, float, bool]],
    ) -> None:
        """Execute CPU fused AdamW and async H2D writeback for captured parameter jobs."""
        t_cpu0 = time.perf_counter()
        prev_threads = torch.get_num_threads()
        try:
            t_d2h0 = time.perf_counter()
            if self._d2h_stream is not None:
                self._d2h_stream.synchronize()
            self.last_d2h_wait_ms = (time.perf_counter() - t_d2h0) * 1000.0
            torch.set_num_threads(self.cpu_adam_threads)
            # Process in reverse order (shallowest offloaded layer FIRST, e.g. layer 20 -> 21 -> 22 -> 23)
            # so the layer needed earliest in the next forward pass finishes H2D first!
            for p, scale, lr, beta1, beta2, wd, eps, maximize in reversed(jobs):
                cpu_g = self._cpu_grads[p]
                if scale != 1.0:
                    cpu_g.mul_(scale)
                st = self._cpu_states[p]
                st["step"].add_(1)
                cpu_p = self._cpu_params[p]
                torch._fused_adamw_(
                    [cpu_p],
                    [cpu_g],
                    [st["exp_avg"]],
                    [st["exp_avg_sq"]],
                    [],
                    [st["step"]],
                    lr=lr,
                    beta1=beta1,
                    beta2=beta2,
                    weight_decay=wd,
                    eps=eps,
                    amsgrad=False,
                    maximize=maximize,
                )
                lp = p.to_local() if isinstance(p, DTensor) else p
                if self._h2d_stream is not None:
                    with torch.cuda.stream(self._h2d_stream):
                        lp.copy_(cpu_p, non_blocking=True)
                else:
                    lp.copy_(cpu_p)
                self._offload_has_grad[p] = False
                self._offload_grad_sq[p] = None
        except BaseException as exc:
            self._pending_exc = exc
        finally:
            torch.set_num_threads(prev_threads)
            self.last_cpu_adam_ms = (time.perf_counter() - t_cpu0) * 1000.0
            self._pending_done.set()

    @torch.no_grad()
    def step(self, closure=None):
        t_step0 = time.perf_counter()
        self.wait_pending_cpu_step()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._sync_cpu_params_if_needed()
        if not self.offload_grads:
            for p, _ in self._offload_params:
                if p.grad is not None:
                    g_local = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
                    self._cpu_grads[p].copy_(g_local)
                    self._offload_has_grad[p] = True
                    p.grad = None
        else:
            self.drain_ready_grads()

        edp_mesh = getattr(self, "_edp_mesh", None)
        jobs: list[tuple[torch.Tensor, float, float, float, float, float, float, bool]] = []
        for p, group in self._offload_params:
            if not self._offload_has_grad[p]:
                continue
            is_edp = (
                edp_mesh is not None
                and hasattr(p, "device_mesh")
                and p.device_mesh == edp_mesh
            )
            scale = (self._moe_grad_scale if is_edp else 1.0) * self._clip_coef
            lr = float(group["lr"].item() if torch.is_tensor(group["lr"]) else group["lr"])
            beta1, beta2 = group["betas"]
            jobs.append((
                p,
                scale,
                lr,
                float(beta1),
                float(beta2),
                float(group["weight_decay"]),
                float(group["eps"]),
                bool(group["maximize"]),
            ))

        # 1. Launch GPU fused AdamW asynchronously for all GPU-resident params.
        gpu_ready = [
            (p, group) for p, group in self._gpu_params if p.grad is not None
        ]
        for _, group_entries in groupby(gpu_ready, key=lambda entry: id(entry[1])):
            batch = list(group_entries)
            group = batch[0][1]
            local_params = []
            local_grads = []
            local_exp_avgs = []
            local_exp_avg_sqs = []
            steps = []
            for p, _ in batch:
                st = self._init_gpu_state_if_needed(p)
                st["step"].add_(1)
                local_params.append(p.to_local() if isinstance(p, DTensor) else p)
                local_grads.append(
                    p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
                )
                ea = st["exp_avg"]
                eas = st["exp_avg_sq"]
                local_exp_avgs.append(ea.to_local() if isinstance(ea, DTensor) else ea)
                local_exp_avg_sqs.append(
                    eas.to_local() if isinstance(eas, DTensor) else eas
                )
                steps.append(st["step"])
            beta1, beta2 = group["betas"]
            torch._fused_adamw_(
                local_params,
                local_grads,
                local_exp_avgs,
                local_exp_avg_sqs,
                [],
                steps,
                lr=group["lr"],
                beta1=beta1,
                beta2=beta2,
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                amsgrad=False,
                maximize=group["maximize"],
            )

        # 2. Launch CPU fused AdamW + async H2D writeback (overlapped with next forward).
        self._clip_coef = 1.0
        self._moe_grad_scale = 1.0
        if jobs:
            self._pending_exc = None
            self._pending_done.clear()
            if self._async_cpu_step:
                self._pending_thread = threading.Thread(
                    target=self._run_cpu_adamw_jobs,
                    args=(jobs,),
                    daemon=True,
                )
                self._pending_thread.start()
            else:
                self._run_cpu_adamw_jobs(jobs)
                self.wait_pending_cpu_step()

        self.last_step_total_ms = (time.perf_counter() - t_step0) * 1000.0
        return loss

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True):
        if self._pending_done.is_set():
            for p, _ in self._offload_params:
                self._offload_has_grad[p] = False
                self._offload_grad_sq[p] = None
        self._clip_coef = 1.0
        self._moe_grad_scale = 1.0
        return super().zero_grad(set_to_none=set_to_none)

    def state_dict(self, *args, **kwargs):
        self.wait_pending_cpu_step()
        # Ensure GPU-resident params also have state shells allocated so DCP
        # resume into a fresh SelectiveHybridAdamW finds every parameter entry.
        for param, _ in self._gpu_params:
            self._init_gpu_state_if_needed(param)
        state_dict = super().state_dict(*args, **kwargs)
        params = list(chain.from_iterable(group["params"] for group in self.param_groups))
        for param_id, entry in list(state_dict["state"].items()):
            param = params[param_id] if isinstance(param_id, int) and param_id < len(params) else None
            if param is not None and param in self._offload_param_set:
                checkpoint_entry = dict(entry)
                for key in self.state_keys:
                    checkpoint_entry[key] = wrap_cpu_state(
                        entry[key], param, self._checkpoint_meshes
                    )
                state_dict["state"][param_id] = checkpoint_entry
        return state_dict

    def load_state_dict(self, state_dict):
        self.wait_pending_cpu_step()
        state_dict = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            replacement = hook(self, state_dict)
            if replacement is not None:
                state_dict = replacement

        groups = self.param_groups
        saved_groups = state_dict["param_groups"]
        if len(groups) != len(saved_groups):
            raise ValueError(
                f"loaded state dict has {len(saved_groups)} parameter groups; "
                f"optimizer has {len(groups)}"
            )
        for group, saved in zip(groups, saved_groups):
            for key, value in saved.items():
                if key != "params":
                    group[key] = value

        current_params = [p for group in groups for p in group["params"]]
        saved_ids = [p for group in saved_groups for p in group["params"]]
        param_map = dict(zip(saved_ids, current_params))

        for saved_id, saved_state in state_dict["state"].items():
            param = param_map.get(saved_id)
            if param is None:
                raise ValueError(f"loaded state dict contains unknown param id {saved_id!r}")
            if param in self._offload_param_set:
                cpu_state = self._cpu_states[param]
                for key, value in saved_state.items():
                    if isinstance(value, DTensor):
                        value = value.to_local()
                    if key == "step":
                        if not torch.is_tensor(value):
                            value = torch.tensor(value, dtype=torch.float32)
                        cpu_state["step"].copy_(value.to("cpu"))
                    elif key in self.state_keys:
                        cpu_state[key].copy_(value.to("cpu"))
            else:
                gpu_state = self._init_gpu_state_if_needed(param)
                for key, value in saved_state.items():
                    if key == "step":
                        if not torch.is_tensor(value):
                            value = torch.tensor(value, dtype=torch.float32)
                        gpu_state["step"].copy_(value.to(gpu_state["step"].device))
                    elif key in self.state_keys:
                        dst = gpu_state[key]
                        src_local = value.to_local() if isinstance(value, DTensor) else value
                        dst_local = dst.to_local() if isinstance(dst, DTensor) else dst
                        dst_local.copy_(src_local.to(dst_local.device))
        self._cpu_params_synced = False
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)
