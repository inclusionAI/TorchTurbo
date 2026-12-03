from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from enum import IntEnum
from typing import TYPE_CHECKING

from typing_extensions import override

import torch

from torchturbo.logging import get_logger

from .base import BaseProfiler, CommPattern, DeviceRuntime, TurboDevice

if TYPE_CHECKING:
    from torch.distributed.distributed_c10d import ProcessGroup

logger = get_logger(__name__)

# Ascend environment variable reference:
# https://www.hiascend.com/document/detail/zh/Pytorch/600/apiref/apilist/ptaoplist_001052.html
_NPU_ENV_DEFAULTS = {
    "HCCL_CONNECT_TIMEOUT": "7200",
    "HCCL_EXEC_TIMEOUT": "7200",
    "HCCL_EVENT_TIMEOUT": "14500",
    "ACL_DEVICE_SYNC_TIMEOUT": "14400",
    # AI_CPU is default for A3; AIV does not support multi-comm-domain parallelism.
    "HCCL_OP_EXPANSION_MODE": "AI_CPU",
    "ASCEND_GLOBAL_LOG_LEVEL": "3",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "HCCL_ASYNC_ERROR_HANDLING": "0",
}

_NPU_DETERMINISTIC_ENV = {
    "HCCL_DETERMINISTIC": "True",
    "LCCL_DETERMINISTIC": "1",
    "CLOSE_MATMUL_K_SHIFT": "1",
    "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
    "ATB_LLM_LCOC_ENABLE": "0",
}


class HcclCommPolicy:
    """Per-communicator HCCL configuration policy for the NPU runtime.

    Communicators get their HCCL options through :meth:`options_for`;
    ``None`` keeps the process-wide defaults. Each HCCL knob is an
    ``_apply_*`` method contributing entries to ``hccl_config``.
    """

    #: Kill switch for per-group AIV op expansion (default on).
    AIV_EXPANSION_ENV = "TORCH_TURBO_HCCL_AIV_EXPANSION"

    class OpExpansionMode(IntEnum):
        """``HcclCommConfig::hcclOpExpansionMode`` values."""

        DEFAULT = 0
        HOST = 1
        AI_CPU = 2
        AIV = 3

    _FALSY_VALUES = ("0", "false", "no", "off")
    _TRUTHY_VALUES = ("", "1", "true", "yes", "on")

    def __init__(self) -> None:
        self._aiv_owner: str | None = None

    @property
    def aiv_owner(self) -> str | None:
        """Name of the process group currently holding the AIV slot."""
        return self._aiv_owner

    def options_for(
        self,
        owner: str,
        pattern: CommPattern,
        *,
        group_size: int | None = None,
    ) -> object | None:
        """Return HCCL options for a new communicator, or ``None`` for the
        process-wide defaults. ``group_size`` skips trivial communicators."""
        if group_size is not None and group_size <= 1:
            logger.info(
                "%s is a trivial communicator; skipping HCCL specialization.",
                owner,
            )
            return None

        hccl_config: dict[str, object] = {}
        self._apply_op_expansion(owner, pattern, hccl_config)
        if not hccl_config:
            return None
        return self._make_options(hccl_config)

    def _apply_op_expansion(
        self,
        owner: str,
        pattern: CommPattern,
        hccl_config: dict[str, object],
    ) -> None:
        """Promote one ALL_TO_ALL communicator to AIV op expansion.

        HCCL allows only one AIV communicator per process, and only while
        the process-wide HCCL_OP_EXPANSION_MODE stays AI_CPU.
        """
        if pattern is not CommPattern.ALL_TO_ALL:
            return
        if not self._aiv_expansion_enabled():
            logger.info(
                "%s keeps the default communicator: %s is off.",
                owner,
                self.AIV_EXPANSION_ENV,
            )
            return
        if self._aiv_owner is not None:
            logger.warning(
                "%s requested AIV op expansion, but %s already owns the only "
                "AIV-expanded communicator; this group keeps "
                "HCCL_OP_EXPANSION_MODE.",
                owner,
                self._aiv_owner,
            )
            return
        mode = self._expansion_mode()
        if mode is not self.OpExpansionMode.AI_CPU:
            logger.info(
                "%s keeps HCCL_OP_EXPANSION_MODE=%s; the AIV override only "
                "applies when it is AI_CPU.",
                owner,
                mode.name,
            )
            return
        self._aiv_owner = owner
        hccl_config["hccl_op_expansion_mode"] = int(self.OpExpansionMode.AIV)
        logger.info(
            "%s uses AIV op expansion; every other communicator keeps "
            "AI_CPU.",
            owner,
        )

    @classmethod
    def _expansion_mode(cls) -> OpExpansionMode:
        """Expansion mode the whole process runs under (default AI_CPU)."""
        name = os.environ.get("HCCL_OP_EXPANSION_MODE", "AI_CPU").strip().upper()
        try:
            return cls.OpExpansionMode[name]
        except KeyError:
            logger.warning(
                "Unrecognized HCCL_OP_EXPANSION_MODE=%r; assuming AI_CPU.",
                name,
            )
            return cls.OpExpansionMode.AI_CPU

    @classmethod
    def _aiv_expansion_enabled(cls) -> bool:
        """Whether per-group AIV expansion is enabled (default: on)."""
        value = os.environ.get(cls.AIV_EXPANSION_ENV, "").strip().lower()
        if value in cls._FALSY_VALUES:
            return False
        if value not in cls._TRUTHY_VALUES:
            logger.warning(
                "Unrecognized %s=%r; per-group AIV expansion stays enabled.",
                cls.AIV_EXPANSION_ENV,
                value,
            )
        return True

    @classmethod
    def _make_options(cls, hccl_config: Mapping[str, object]) -> object:
        """Wrap ``hccl_config`` into ProcessGroupHCCL options."""
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL

        options = ProcessGroupHCCL.Options()
        options.hccl_config = dict(hccl_config)
        return options


class _NpuProfiler(BaseProfiler):
    def __init__(
        self,
        output_dir: str,
        worker_name: str,
        profiling_enabled: bool,
        memory_snapshot_steps: int | None,
    ) -> None:
        self._profiler = None
        if profiling_enabled:
            import torch_npu

            experimental_config = torch_npu.profiler._ExperimentalConfig(
                export_type=[torch_npu.profiler.ExportType.Text],
                profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
                mstx=False,
                aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                l2_cache=False,
                op_attr=False,
                data_simplification=False,
                record_op_args=False,
                gc_detect_threshold=None,
            )

            self._profiler = torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                schedule=torch_npu.profiler.schedule(
                    wait=0, warmup=10, active=1, repeat=1, skip_first=1
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                    output_dir, worker_name=worker_name
                ),
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_modules=False,
                with_flops=False,
                experimental_config=experimental_config,
            )
        self._snapshot_path = os.path.join(
            os.path.dirname(output_dir),
            "memory_snapshot",
            f"{worker_name}.pickle",
        )
        self._memory_snapshot_steps = memory_snapshot_steps
        self._memory_snapshot_active = False
        self._step = 0

    def start(self) -> None:
        if self._profiler is not None:
            self._profiler.start()
        if self._memory_snapshot_steps is not None:
            torch.npu.memory._record_memory_history()
            self._memory_snapshot_active = True

    def step(self) -> None:
        self._step += 1
        if self._memory_snapshot_active and self._step == self._memory_snapshot_steps:
            self._memory_snapshot_active = False
            try:
                torch.npu.memory._dump_snapshot(self._snapshot_path)
            finally:
                torch.npu.memory._record_memory_history(enabled=None)
        if self._profiler is not None:
            self._profiler.step()

    def stop(self) -> None:
        if self._memory_snapshot_active:
            self._memory_snapshot_active = False
            torch.npu.memory._record_memory_history(enabled=None)
        if self._profiler is not None:
            self._profiler.stop()


class NpuRuntime(DeviceRuntime):
    turbo_device = TurboDevice.NPU
    dist_backend = "hccl"

    def __init__(self) -> None:
        self._initialized = False
        self._hccl_comm_policy = HcclCommPolicy()

    @property
    def supports_async_streams(self) -> bool:
        return True

    def available(self) -> bool:
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return False
        return hasattr(torch, "npu") and torch.npu.is_available()

    def initialize(self) -> None:
        if self._initialized:
            return
        import torch_npu  # noqa: F401
        from torch_npu.contrib import transfer_to_npu as _  # noqa: F401
        for name, value in _NPU_ENV_DEFAULTS.items():
            os.environ.setdefault(name, value)

        self._initialized = True

    def use_deterministic_algorithms(self) -> None:
        super().use_deterministic_algorithms()
        for name, value in _NPU_DETERMINISTIC_ENV.items():
            os.environ[name] = value

    @override
    def _dim_backend_overrides(
        self,
        mesh_shape: tuple[int, ...],
        mesh_dim_names: tuple[str, ...] | None,
        dim_patterns: Mapping[str, CommPattern] | None,
    ) -> dict[str, object] | None:
        """Ask the HCCL policy for per-dimension communicator options."""
        if not dim_patterns or mesh_dim_names is None:
            return None
        overrides: dict[str, object] = {}
        for name, pattern in dim_patterns.items():
            options = self._hccl_comm_policy.options_for(
                owner=f"mesh dimension {name!r}",
                pattern=pattern,
                group_size=mesh_shape[mesh_dim_names.index(name)],
            )
            if options is not None:
                overrides[name] = options
        return overrides or None

    def new_process_group(
        self,
        ranks: Sequence[int],
        *,
        pattern: CommPattern = CommPattern.DEFAULT,
    ) -> ProcessGroup:
        """Create a process group, letting the HCCL policy configure it."""
        import torch.distributed as dist

        ranks = list(ranks)
        pg_options = self._hccl_comm_policy.options_for(
            owner=f"process group {ranks}",
            pattern=pattern,
            group_size=len(set(ranks)),
        )
        return dist.new_group(ranks, pg_options=pg_options)

    @property
    def _npu(self):
        return torch.npu

    def current_device(self):
        return self._npu.current_device()

    def set_device(self, device: int) -> None:
        self._npu.set_device(device)

    def synchronize(self) -> None:
        if self.available():
            self._npu.synchronize()

    def empty_cache(self) -> None:
        if self.available():
            self._npu.empty_cache()

    def memory_info(self) -> tuple[int, int]:
        if not hasattr(self._npu, "mem_get_info"):
            raise NotImplementedError(
                f"{type(self).__name__} does not implement memory_info()."
            )
        return self._npu.mem_get_info()

    def memory_reserved(self) -> int:
        return self._npu.memory_reserved()

    def memory_allocated(self) -> int:
        return self._npu.memory_allocated()

    def stream(self, stream=None):
        if stream is None:
            return nullcontext()
        return self._npu.stream(stream)

    def current_stream(self):
        if not self.available():
            return None
        return self._npu.current_stream()

    def new_stream(self, priority: int = 0):
        try:
            return self._npu.Stream(priority=priority)
        except TypeError:
            return self._npu.Stream()

    def new_event(self):
        return self._npu.Event()

    def manual_seed_all(self, seed: int) -> None:
        self._npu.manual_seed_all(seed)

    def profiler(
        self,
        *,
        output_dir: str,
        worker_name: str,
        profiling_enabled: bool,
        memory_snapshot_steps: int | None,
    ) -> BaseProfiler:
        return _NpuProfiler(
            output_dir,
            worker_name,
            profiling_enabled,
            memory_snapshot_steps,
        )
