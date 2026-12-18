#!/usr/bin/env python3
"""Measure CUDA SFT training and summarize probe JSONL files.

The ``run`` subcommand delegates training to ``scripts/runs/run_swift.py`` and
records training boundaries, per-rank optimizer and scheduler state, sampled
backbone/MoE parameter updates, device-side token counts, synchronized callback
step timing, per-rank peak CUDA memory usage, and Trainer log metrics.

The ``summarize`` subcommand uses only the Python standard library. It validates
run boundaries, step ordering, world size consistency, and resume continuity,
writing ``loss_curve.csv`` and ``baseline_summary.json`` to ``--output-dir``.

Step timing covers the Trainer callback window (``on_step_begin`` to
``on_step_end``), excluding data loading outside that window, logging, and
checkpoint saving. Token aggregation assumes data-parallel ownership with
``sp_size == 1``. Parameter deltas describe deterministic strided samples of
local parameter shards.

Distributed error propagation assumes a functioning process group and
symmetric training callback boundaries. Trainer logging may be rank-local.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import runpy
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

if TYPE_CHECKING:
    from torch import Tensor
    from torch.nn import Module
    from torch.optim import Optimizer
    from transformers import (
        Seq2SeqTrainer,
        TrainerControl,
        TrainerState,
        TrainingArguments,
    )

_SCRIPT_DIR = Path(__file__).resolve().parent
_RUN_SWIFT = _SCRIPT_DIR.parent / "run_swift.py"
_REPO_ROOT = _SCRIPT_DIR.parents[2]

_GIB = 1024**3
_MAX_SAMPLES = 4096
_MEASUREMENT_SCOPE = (
    "callback_step_window_excluding_dataloader_logging_checkpointing"
)

# Representative trainable parameters spanning Ling-3.0-tiny backbone and MoE.
_PARAM_TARGETS: dict[str, tuple[str, ...]] = {
    "embedding": ("model.word_embeddings.weight",),
    "kda_attention": ("model.layers.0.attention.q_proj.weight",),
    "dense_mlp": ("model.layers.0.mlp.gate_proj.weight",),
    "moe_router": ("model.layers.1.mlp.router.weight",),
    "moe_shared_expert": ("model.layers.1.mlp.shared_experts.gate_proj.weight",),
    "moe_experts_fc1": ("model.layers.1.mlp.experts.fc1_linear.weight",),
    "moe_experts_fc2": ("model.layers.1.mlp.experts.fc2_linear.weight",),
    "mla_attention": ("model.layers.3.attention.kv_b_proj.weight",),
    "output_head": ("lm_head.weight",),
}

_LOG_FIELDS = ("loss", "learning_rate", "grad_norm", "mfu", "z_loss")

_CSV_FIELDS = (
    "run_index",
    "run_id",
    "global_step",
    "is_warmup",
    "loss",
    "grad_norm",
    "learning_rate",
    "lr_before_step",
    "lr_after_step",
    "mfu",
    "z_loss",
    "step_time_s",
    "num_effective_tokens",
    "num_supervised_tokens",
    "effective_tokens_per_s",
    "supervised_tokens_per_s",
    "peak_allocated_gib_per_rank",
    "peak_reserved_gib_per_rank",
)

_STEADY_METRICS = (
    "step_time_s_mean",
    "step_time_s_median",
    "effective_tokens_per_s_mean",
    "effective_tokens_per_s_median",
    "aggregate_effective_tokens_per_s",
    "aggregate_supervised_tokens_per_s",
)

_Row = dict[str, Any]
_RankError = tuple[str, str]
_T = TypeVar("_T")

_RANK_ERROR_TYPES: dict[str, type[Exception]] = {
    "FileExistsError": FileExistsError,
    "FloatingPointError": FloatingPointError,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
}


class _Run(NamedTuple):
    """Represent one complete or legacy probe run."""

    path: Path
    begin: _Row
    events: list[_Row]
    end: _Row


class _ParamSnapshot(NamedTuple):
    """Store a CPU parameter sample and its local sampling geometry."""

    sample: Tensor
    local_numel: int
    stride: int


def _gather(value: _T) -> list[_T]:
    """Gather a small Python object from every distributed rank."""
    import torch.distributed as dist

    if not dist.is_initialized():
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError(
                "Distributed training requires an initialized process group."
            )
        return [value]

    values: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def _error_info(exc: Exception) -> _RankError:
    """Convert a local exception into a serializable error description."""
    for name, error_type in _RANK_ERROR_TYPES.items():
        if isinstance(exc, error_type):
            return name, str(exc)
    return "RuntimeError", f"{type(exc).__name__}: {exc}"


def _raise_rank_errors(errors: Sequence[_RankError | None]) -> None:
    """Raise the first reported error in deterministic rank order."""
    for rank, error in enumerate(errors):
        if error is None:
            continue
        name, message = error
        error_type = _RANK_ERROR_TYPES.get(name, RuntimeError)
        raise error_type(f"Rank {rank}: {message}")


def _raise_if_any_rank_failed(
    local_error: tuple[str, str] | None,
) -> None:
    """Propagate a local failure consistently across all distributed ranks.

    Args:
        local_error: Exception type and message, or None on success.

    Raises:
        FileExistsError: If a probe file already contains data.
        FloatingPointError: If a rank reports non-finite measurements.
        ValueError: If a rank reports invalid input or configuration.
        TypeError: If a rank reports an unsupported object type.
        RuntimeError: If a rank reports another runtime failure.
    """
    _raise_rank_errors(_gather(local_error))


@contextmanager
def _synchronized_errors(
    pending_error: _RankError | None = None,
) -> Iterator[None]:
    """Synchronize failures from a block of strictly rank-local work.

    Every rank must enter this context at the same callback boundary. The
    protected block must contain no distributed collectives.

    Args:
        pending_error: An earlier error deferred to this boundary.

    Yields:
        Control to the rank-local operation.
    """
    local_error = pending_error
    try:
        yield
    except Exception as exc:
        if local_error is None:
            local_error = _error_info(exc)
    _raise_if_any_rank_failed(local_error)


def _gather_checked(
    local: _T,
    local_error: _RankError | None,
) -> list[_T]:
    """Gather local results and errors in a single collective.

    Args:
        local: Local result or a placeholder when extraction failed.
        local_error: Serialized local exception, if any.

    Returns:
        Results from all ranks after successful error validation.
    """
    gathered = _gather((local, local_error))
    _raise_rank_errors([error for _, error in gathered])
    return [value for value, _ in gathered]


def _check_probe_file(path: Path, overwrite: bool) -> None:
    """Validate the probe destination before writing training events."""
    if not path.exists():
        return
    if not path.is_file():
        raise ValueError(f"Invalid probe file: {path}")
    if not overwrite and path.stat().st_size != 0:
        raise FileExistsError(
            f"Probe file is not empty: {path}. "
            "Use --overwrite or choose a new file."
        )


def _package_version(distribution: str) -> str | None:
    """Return an installed distribution version when available."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _git_metadata() -> _Row:
    """Read the repository revision and working tree status."""

    def read_git(*args: str) -> str:
        """Run a read-only Git metadata query."""
        return subprocess.run(
            ["git", "-C", str(_REPO_ROOT), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

    try:
        head = read_git("rev-parse", "HEAD")
        dirty = bool(read_git("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return {
            "git_head": None,
            "working_tree_dirty": None,
        }

    return {
        "git_head": head,
        "working_tree_dirty": dirty,
    }


def _runtime_metadata(args: TrainingArguments) -> _Row:
    """Collect software, device, and training configuration metadata."""
    import torch
    import transformers

    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    scheduler_type = args.lr_scheduler_type
    if isinstance(scheduler_type, Enum):
        scheduler_type = scheduler_type.value

    return {
        "gpu_name": properties.name,
        "gpu_memory_gib": round(properties.total_memory / _GIB, 4),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "ms_swift_version": _package_version("ms-swift"),
        "fla_core_version": _package_version("fla-core"),
        "flash_attn_version": _package_version("flash-attn"),
        "learning_rate": float(args.learning_rate),
        "lr_scheduler_type": str(scheduler_type),
        "seed": int(args.seed),
        "data_seed": args.data_seed,
        "requested_max_steps": int(args.max_steps),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "measurement_scope": _MEASUREMENT_SCOPE,
        **_git_metadata(),
    }


def _local_sample(
    param: Tensor,
    *,
    max_samples: int = _MAX_SAMPLES,
) -> _ParamSnapshot:
    """Copy a deterministic strided sample of a local parameter shard.

    Args:
        param: Parameter or distributed parameter to sample.
        max_samples: Maximum number of elements retained on the CPU.

    Returns:
        The sampled tensor, local element count, and sampling stride.

    Raises:
        ValueError: If the maximum sample count is not positive.
    """
    import torch
    from torch.distributed.tensor import DTensor

    if max_samples <= 0:
        raise ValueError("max_samples must be positive.")

    local = param.detach()
    if isinstance(local, DTensor):
        local = local.to_local()

    flat = local.reshape(-1)
    local_numel = flat.numel()
    stride = max(1, (local_numel + max_samples - 1) // max_samples)
    sample = flat[::stride][:max_samples].to(
        device="cpu",
        dtype=torch.float32,
        copy=True,
    )
    return _ParamSnapshot(sample, local_numel, stride)


def _snapshot_representative_params(
    model: Module,
) -> tuple[dict[str, _ParamSnapshot], dict[str, str], list[str]]:
    """Snapshot representative trainable parameters on the local rank.

    Args:
        model: Trainer model exposing named parameters.

    Returns:
        CPU snapshots keyed by parameter name, matched target names, and
        missing target names.

    Raises:
        RuntimeError: If ranks select different parameter names.
    """
    matched_params: dict[str, str] = {}
    samples: dict[str, _ParamSnapshot] = {}
    local_error: _RankError | None = None

    try:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            for target, names in _PARAM_TARGETS.items():
                if target in matched_params:
                    continue
                if name in names:
                    samples[name] = _local_sample(param)
                    matched_params[target] = name
            if len(matched_params) == len(_PARAM_TARGETS):
                break
    except Exception as exc:
        local_error = _error_info(exc)

    selections = _gather_checked(matched_params, local_error)
    if any(selection != selections[0] for selection in selections):
        raise RuntimeError(
            "Representative parameter names differ across ranks."
        )

    missing_params = [
        target for target in _PARAM_TARGETS if target not in matched_params
    ]
    return samples, matched_params, missing_params


def _compute_param_deltas(
    model: Module,
    before: dict[str, _ParamSnapshot | Tensor],
) -> dict[str, _Row]:
    """Compute maximum local sampled absolute and relative deltas across ranks.

    Each rank normalizes its sampled L2 delta against its own sampled
    baseline. Only scalar metrics and counts are gathered across ranks.
    Legacy tensor snapshots support sample shape validation. Structured
    snapshots additionally validate local shard size and sampling stride.

    Args:
        model: Model after training.
        before: Local CPU samples or structured parameter snapshots.

    Returns:
        Per-parameter sampled deltas and sample counts.

    Raises:
        FloatingPointError: If a sample or derived metric is non-finite.
        RuntimeError: If a parameter disappears or its sampling geometry
            changes.
    """
    import torch

    local_values: dict[str, tuple[float, float, int]] = {}
    local_error: _RankError | None = None

    try:
        current = dict(model.named_parameters()) if before else {}

        for name in sorted(before):
            if name not in current:
                raise RuntimeError(
                    f"Missing parameters or changed sample shapes: {name}"
                )

            snapshot = before[name]
            after = _local_sample(current[name])

            if isinstance(snapshot, _ParamSnapshot):
                before_slice = snapshot.sample
                if (
                    snapshot.local_numel != after.local_numel
                    or snapshot.stride != after.stride
                ):
                    raise RuntimeError(
                        "Changed local parameter sampling geometry for "
                        f"{name}: local_numel={snapshot.local_numel} to "
                        f"{after.local_numel}, stride={snapshot.stride} to "
                        f"{after.stride}."
                    )
            else:
                before_slice = snapshot

            after_slice = after.sample
            if before_slice.shape != after_slice.shape:
                raise RuntimeError(
                    "Missing parameters or changed sample shapes: "
                    f"{name} ({tuple(before_slice.shape)} to "
                    f"{tuple(after_slice.shape)})"
                )

            if (
                not bool(torch.isfinite(before_slice).all().item())
                or not bool(torch.isfinite(after_slice).all().item())
            ):
                raise FloatingPointError(
                    f"Non-finite sampled parameter metrics: {name}"
                )

            diff = float(
                torch.linalg.vector_norm(
                    after_slice - before_slice,
                    dtype=torch.float64,
                ).item()
            )
            base = float(
                torch.linalg.vector_norm(
                    before_slice,
                    dtype=torch.float64,
                ).item()
            )
            local_rel_delta = diff / (base + 1e-8)

            if not all(
                math.isfinite(value)
                for value in (diff, base, local_rel_delta)
            ):
                raise FloatingPointError(
                    f"Non-finite sampled parameter metrics: {name}"
                )

            local_values[name] = (
                diff,
                local_rel_delta,
                after_slice.numel(),
            )
    except Exception as exc:
        local_error = _error_info(exc)

    # Empty snapshots also participate so a rank cannot skip the collective.
    rank_values = _gather_checked(local_values, local_error)
    names = sorted(rank_values[0])
    if any(sorted(values) != names for values in rank_values):
        raise RuntimeError(
            "Representative parameter names differ across ranks."
        )

    result: dict[str, _Row] = {}
    for name in names:
        sampled_delta_l2 = max(values[name][0] for values in rank_values)
        sampled_rel_delta = max(values[name][1] for values in rank_values)
        counts = [values[name][2] for values in rank_values]
        result[name] = {
            "sampled_delta_l2": sampled_delta_l2,
            "sampled_rel_delta": sampled_rel_delta,
            "num_sampled_elements": sum(counts),
            "num_sampled_elements_per_rank": counts,
            "updated": sampled_delta_l2 > 0.0,
        }
    return result


def _unwrap_optimizer(optimizer: object) -> Optimizer:
    """Resolve a supported PyTorch or Accelerate optimizer."""
    import torch

    try:
        from accelerate.optimizer import AcceleratedOptimizer
    except ImportError:
        pass
    else:
        # AcceleratedOptimizer can itself inherit torch.optim.Optimizer.
        if isinstance(optimizer, AcceleratedOptimizer):
            inner = optimizer.optimizer
            if not isinstance(inner, torch.optim.Optimizer):
                raise TypeError(
                    "The wrapped optimizer must be a torch.optim.Optimizer."
                )
            return inner

    if isinstance(optimizer, torch.optim.Optimizer):
        return optimizer

    raise TypeError(
        f"Unsupported optimizer type: {type(optimizer).__name__}"
    )


def _unwrap_scheduler(lr_scheduler: Any) -> Any:
    """Resolve an Accelerate scheduler to its underlying scheduler."""
    if lr_scheduler is None:
        return None

    try:
        from accelerate.scheduler import AcceleratedScheduler
    except ImportError:
        return lr_scheduler

    if isinstance(lr_scheduler, AcceleratedScheduler):
        return lr_scheduler.scheduler
    return lr_scheduler


def _scheduler_metadata(lr_scheduler: Any) -> _Row:
    """Extract scheduler configuration from the live scheduler object.

    Unknown scheduler horizons and warmup lengths remain None. Trainer
    maximum steps are recorded independently at each training boundary.

    Args:
        lr_scheduler: PyTorch scheduler, Accelerate wrapper, or None.

    Returns:
        Scheduler presence, horizon, warmup length, and minimum LR rate.
    """
    import torch

    scheduler = _unwrap_scheduler(lr_scheduler)
    horizon: int | None = None
    warmup: int | None = None
    min_lr_rate: float | None = None

    if isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
        if scheduler.lr_lambdas:
            fn = scheduler.lr_lambdas[0]
            if isinstance(fn, functools.partial):
                keywords = fn.keywords or {}
                if keywords.get("num_training_steps") is not None:
                    horizon = _nonnegative_int(
                        keywords["num_training_steps"],
                        "scheduler_horizon_steps",
                    )
                if keywords.get("num_warmup_steps") is not None:
                    warmup = _nonnegative_int(
                        keywords["num_warmup_steps"],
                        "scheduler_warmup_steps",
                    )
                if keywords.get("min_lr_rate") is not None:
                    min_lr_rate = _finite_float(
                        keywords["min_lr_rate"],
                        "scheduler_min_lr_rate",
                    )
    elif isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
        horizon = _nonnegative_int(
            scheduler.T_max,
            "scheduler_horizon_steps",
        )

    return {
        "has_scheduler": scheduler is not None,
        "scheduler_horizon_steps": horizon,
        "scheduler_warmup_steps": warmup,
        "scheduler_min_lr_rate": min_lr_rate,
    }


def _optimizer_lrs(optimizer: object) -> list[float]:
    """Read and validate live optimizer parameter group learning rates."""
    inner = _unwrap_optimizer(optimizer)
    lrs = [float(group["lr"]) for group in inner.param_groups]
    if not all(math.isfinite(lr) for lr in lrs):
        raise FloatingPointError("Non-finite optimizer learning rate.")
    return lrs


def _scheduler_lrs(lr_scheduler: Any) -> list[float] | None:
    """Read scheduler learning rates when a scheduler is available."""
    scheduler = _unwrap_scheduler(lr_scheduler)
    if scheduler is None:
        return None
    lrs = [float(lr) for lr in scheduler.get_last_lr()]
    if not all(math.isfinite(lr) for lr in lrs):
        raise FloatingPointError("Non-finite scheduler learning rate.")
    return lrs


def _step_lrs(kwargs: _Row) -> list[float] | None:
    """Prefer live optimizer learning rates at a step boundary."""
    if "optimizer" in kwargs and kwargs["optimizer"] is not None:
        return _optimizer_lrs(kwargs["optimizer"])
    return _scheduler_lrs(kwargs.get("lr_scheduler"))


def _optimizer_state(
    optimizer: object,
    lr_scheduler: Any,
) -> _Row:
    """Collect optimizer and scheduler state from every rank.

    Args:
        optimizer: Local optimizer or Accelerate optimizer wrapper.
        lr_scheduler: Local scheduler or Accelerate scheduler wrapper.

    Returns:
        Per-rank state and the maximum optimizer step across ranks.

    Raises:
        FloatingPointError: If any rank has a non-finite learning rate.
        TypeError: If any rank has an unsupported optimizer.
        RuntimeError: If local optimizer state extraction fails.
    """
    local_state: _Row = {}
    local_error: _RankError | None = None

    try:
        inner = _unwrap_optimizer(optimizer)
        scheduler = _unwrap_scheduler(lr_scheduler)

        steps = [
            int(param_state["step"])
            for param_state in inner.state.values()
            if "step" in param_state and param_state["step"] is not None
        ]
        param_group_lrs = _optimizer_lrs(inner)
        scheduler_last_epoch = (
            int(scheduler.last_epoch) if scheduler is not None else None
        )
        local_state = {
            "min_optimizer_step": min(steps, default=None),
            "max_optimizer_step": max(steps, default=None),
            "num_state_params": len(inner.state),
            "num_params_with_step": len(steps),
            "scheduler_last_epoch": scheduler_last_epoch,
            "param_group_lrs": param_group_lrs,
        }
    except Exception as exc:
        local_error = _error_info(exc)

    states = _gather_checked(local_state, local_error)
    max_steps = [
        rank_state["max_optimizer_step"]
        for rank_state in states
        if rank_state["max_optimizer_step"] is not None
    ]
    primary_state = states[0]
    return {
        "optimizer_state_per_rank": states,
        "optimizer_step": max(max_steps, default=None),
        "scheduler_last_epoch": primary_state["scheduler_last_epoch"],
        "param_group_lrs": primary_state["param_group_lrs"],
        "lr": primary_state["param_group_lrs"],
    }


class _Probe:
    """Record CUDA measurements through Trainer callback methods."""

    def __init__(self, path: Path, overwrite: bool) -> None:
        """Initialize a probe for one training invocation.

        Args:
            path: Destination JSONL file.
            overwrite: Whether training may truncate an existing probe file.
        """
        self.path = path
        self.overwrite = overwrite
        self.run_id = str(uuid.uuid4())

        self.started = False
        self.finished = False
        self.in_step = False
        self.is_primary = False
        self.world_size = 1

        self.step_start = 0.0
        self.lr_before_step: list[float] | None = None
        self.step_token_tensors: list[Tensor] = []
        self.step_supervised_tensors: list[Tensor] = []
        self._step_error: _RankError | None = None
        self._pending_log_error: _RankError | None = None

        self.before: dict[str, _ParamSnapshot] = {}
        self.matched_params: dict[str, str] = {}
        self.missing_params: list[str] = []

    def _emit(self, event: str, **fields: Any) -> None:
        """Write one complete event from rank 0.

        This method performs no collectives. Callers at symmetric callback
        boundaries are responsible for synchronizing write failures.

        Args:
            event: Probe event name.
            **fields: Additional JSON-serializable event fields.

        Raises:
            FileExistsError: If an existing probe file cannot be overwritten.
            ValueError: If the event contains non-finite JSON values.
            OSError: If writing the event fails.
        """
        if not self.is_primary:
            return
        record = {
            "event": event,
            "run_id": self.run_id,
            "world_size": self.world_size,
            **fields,
        }
        line = json.dumps(
            record,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        mode = "w" if event == "train_begin" and self.overwrite else "a"
        with self.path.open(mode, encoding="ascii", newline="\n") as stream:
            if event == "train_begin" and not self.overwrite:
                if stream.tell() != 0:
                    raise FileExistsError(
                        f"Probe file is not empty: {self.path}"
                    )
            stream.write(line + "\n")

    def record_tokens(self, inputs: dict[str, Any]) -> None:
        """Accumulate device-side token counts for one microbatch.

        Packed sequences exclude labels at internal sequence starts. Unpacked
        sequences exclude masked positions when a matching attention mask is
        available. Validation failures are deferred to the next step boundary.

        Args:
            inputs: Trainer inputs for the current microbatch.
        """
        if self._step_error is not None:
            return

        try:
            cu = inputs.get("cu_seq_lens_q")
            attention_mask = inputs.get("attention_mask")

            if cu is not None:
                if cu.ndim != 1 or cu.numel() == 0:
                    raise ValueError(
                        "cu_seq_lens_q must be a non-empty 1D tensor."
                    )
                effective = cu[-1].detach()
            else:
                if attention_mask is None:
                    raise ValueError(
                        "Token accounting requires cu_seq_lens_q or "
                        "attention_mask."
                    )
                if attention_mask.ndim != 2:
                    raise ValueError(
                        "Unpacked token accounting requires a 2D "
                        "attention_mask."
                    )
                effective = attention_mask.detach().ne(0).sum()

            labels = inputs.get("labels")
            supervised: Tensor | None = None

            if labels is not None:
                if labels.ndim != 2:
                    raise ValueError(
                        "Supervised token accounting requires 2D labels."
                    )

                if (
                    cu is not None
                    and labels.shape[0] == 1
                    and labels.shape[1] > 1
                ):
                    import torch

                    seq_len = labels.shape[1]
                    valid = labels.detach().ne(-100)
                    starts = cu.detach()[:-1].to(
                        device=labels.device,
                        dtype=torch.long,
                    )

                    # Invalid starts map to the already excluded first token.
                    # Fixed-size indexing avoids a device-side nonzero sync.
                    starts = starts.masked_fill(
                        (starts < 1) | (starts >= seq_len),
                        0,
                    )
                    valid[0].index_fill_(0, starts, False)
                    supervised = valid[:, 1:].sum()
                else:
                    valid = labels.detach()[:, 1:].ne(-100)
                    if (
                        cu is None
                        and attention_mask is not None
                        and attention_mask.shape == labels.shape
                    ):
                        mask = attention_mask.detach()[:, 1:].ne(0)
                        valid.logical_and_(mask.to(device=valid.device))
                    supervised = valid.sum()

            self.step_token_tensors.append(effective)
            if supervised is not None:
                self.step_supervised_tensors.append(supervised)
        except Exception as exc:
            # A rank-local exception inside compute_loss can strand peers in
            # the remaining forward or backward distributed collectives.
            self._step_error = _error_info(exc)

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Capture initial training state and representative parameters."""
        import torch
        import torch.distributed as dist

        with _synchronized_errors(self._pending_log_error):
            from torchturbo.adapters.msswift import engine_registry

            if self.started:
                raise RuntimeError(
                    "The CUDA probe was attached more than once."
                )
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for probe training.")

            self.is_primary = (
                not dist.is_initialized() or dist.get_rank() == 0
            )
            self.world_size = (
                dist.get_world_size() if dist.is_initialized() else 1
            )
            if self.world_size != int(os.environ.get("WORLD_SIZE", "1")):
                raise RuntimeError(
                    "The initialized world size differs from WORLD_SIZE."
                )

            engine = engine_registry.get_engine()
            sp_size = int(engine.config.parallel_plan.sp_size)
            ep_size = int(engine.config.parallel_plan.ep_size)
            if sp_size != 1:
                raise ValueError(
                    "World-summed token accounting requires sp_size == 1. "
                    f"Received sp_size={sp_size}."
                )

            optimizer = kwargs["optimizer"]
            lr_scheduler = kwargs.get("lr_scheduler")
            model = kwargs["model"]

            if self.is_primary:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                _check_probe_file(self.path, self.overwrite)

        optimizer_state = _optimizer_state(optimizer, lr_scheduler)
        (
            self.before,
            self.matched_params,
            self.missing_params,
        ) = _snapshot_representative_params(model)

        with _synchronized_errors():
            if self.is_primary:
                runtime = _runtime_metadata(args)
                scheduler_metadata = _scheduler_metadata(lr_scheduler)
                self._emit(
                    "train_begin",
                    global_step=int(state.global_step),
                    max_steps=int(state.max_steps),
                    sp_size=sp_size,
                    ep_size=ep_size,
                    token_accounting="world_sum_sp_size_1",
                    **runtime,
                    **scheduler_metadata,
                    **optimizer_state,
                )

        self.started = True
        return control

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Start a synchronized optimizer-step measurement window."""
        import torch
        import torch.distributed as dist

        with _synchronized_errors():
            if not self.started or self.finished or self.in_step:
                raise RuntimeError("Invalid CUDA probe step boundary.")

            self.step_token_tensors.clear()
            self.step_supervised_tensors.clear()
            self._step_error = None
            self.lr_before_step = _step_lrs(kwargs)
            torch.cuda.synchronize()

        # Wait for previous-step logging and checkpointing on every rank.
        if dist.is_initialized():
            dist.barrier()

        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception as exc:
            self._step_error = _error_info(exc)

        self.step_start = time.perf_counter()
        self.in_step = True
        return control

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Finish timing and aggregate completed device-side counters."""
        import torch

        local: _Row = {}
        local_error = self._pending_log_error or self._step_error
        lr_after_step: list[float] | None = None

        try:
            if not self.in_step:
                raise RuntimeError("Missing CUDA probe step_begin event.")

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - self.step_start

            peak_allocated = torch.cuda.max_memory_allocated() / _GIB
            peak_reserved = torch.cuda.max_memory_reserved() / _GIB

            # Scalar extraction runs after the timed CUDA synchronization.
            num_effective_tokens = sum(
                int(value.item()) for value in self.step_token_tensors
            )
            num_supervised_tokens: int | None = None
            if (
                self.step_token_tensors
                and len(self.step_supervised_tensors)
                == len(self.step_token_tensors)
            ):
                num_supervised_tokens = sum(
                    int(value.item()) for value in self.step_supervised_tensors
                )

            lr_after_step = _step_lrs(kwargs)
            local = {
                "global_step": int(state.global_step),
                "step_time_s": elapsed,
                "peak_allocated_gib": peak_allocated,
                "peak_reserved_gib": peak_reserved,
                "num_microbatches": len(self.step_token_tensors),
                "num_effective_tokens": num_effective_tokens,
                "num_supervised_tokens": num_supervised_tokens,
            }
        except Exception as exc:
            if local_error is None:
                local_error = _error_info(exc)
        finally:
            self.in_step = False
            self.step_token_tensors.clear()
            self.step_supervised_tensors.clear()

        ranks = _gather_checked(local, local_error)
        self._pending_log_error = None
        self._step_error = None

        global_steps = [rank["global_step"] for rank in ranks]
        if len(set(global_steps)) != 1:
            raise RuntimeError(
                f"Ranks disagree on global_step: {global_steps}"
            )

        microbatches = [rank["num_microbatches"] for rank in ranks]
        if any(value == 0 for value in microbatches):
            raise RuntimeError(
                "The probed Trainer did not record a training microbatch."
            )
        if len(set(microbatches)) != 1:
            raise RuntimeError(
                f"Ranks disagree on num_microbatches: {microbatches}"
            )

        if any(
            not math.isfinite(rank["step_time_s"])
            or rank["step_time_s"] <= 0.0
            for rank in ranks
        ):
            raise FloatingPointError("Invalid optimizer step duration.")

        for rank_index, rank in enumerate(ranks):
            effective = rank["num_effective_tokens"]
            supervised = rank["num_supervised_tokens"]
            if effective < 0:
                raise ValueError(
                    f"Negative effective token count on rank {rank_index}."
                )
            if supervised is not None and not 0 <= supervised <= effective:
                raise ValueError(
                    "num_supervised_tokens must be non-negative and no "
                    "greater than num_effective_tokens on each rank. "
                    f"Rank {rank_index} reported {supervised} and {effective}."
                )

        per_rank = {
            f"{key}_per_rank": [rank[key] for rank in ranks]
            for key in local
        }
        step_time_s = max(per_rank["step_time_s_per_rank"])
        effective = sum(per_rank["num_effective_tokens_per_rank"])
        supervised_counts = per_rank["num_supervised_tokens_per_rank"]
        supervised = (
            sum(supervised_counts)
            if all(value is not None for value in supervised_counts)
            else None
        )

        if supervised is not None and supervised > effective:
            raise ValueError(
                "num_supervised_tokens exceeds num_effective_tokens."
            )

        with _synchronized_errors():
            if self.is_primary:
                self._emit(
                    "step",
                    global_step=global_steps[0],
                    step_time_s=step_time_s,
                    num_effective_tokens=effective,
                    num_supervised_tokens=supervised,
                    effective_tokens_per_s=effective / step_time_s,
                    supervised_tokens_per_s=(
                        supervised / step_time_s
                        if supervised is not None
                        else None
                    ),
                    lr_before_step=self.lr_before_step,
                    lr_after_step=lr_after_step,
                    **per_rank,
                )

        return control

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> TrainerControl:
        """Record Trainer metrics and defer failures to a symmetric boundary."""
        if (
            not self.started
            or self.finished
            or not self.is_primary
            or not logs
            or self._pending_log_error is not None
        ):
            return control

        # Trainer logging can execute on only one rank.
        try:
            metrics = {
                key: float(logs[key])
                for key in _LOG_FIELDS
                if key in logs and logs[key] is not None
            }
            if metrics:
                self._emit(
                    "log",
                    global_step=int(state.global_step),
                    **metrics,
                )
        except Exception as exc:
            self._pending_log_error = _error_info(exc)

        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Record final optimizer state and sampled parameter updates."""
        with _synchronized_errors(
            self._pending_log_error or self._step_error
        ):
            if not self.started or self.finished or self.in_step:
                raise RuntimeError(
                    "Invalid CUDA probe train_end boundary."
                )
            optimizer = kwargs["optimizer"]
            lr_scheduler = kwargs.get("lr_scheduler")
            model = kwargs["model"]

        self._pending_log_error = None
        self._step_error = None

        optimizer_state = _optimizer_state(optimizer, lr_scheduler)
        deltas = _compute_param_deltas(model, self.before)

        with _synchronized_errors():
            if self.is_primary:
                scheduler_metadata = _scheduler_metadata(lr_scheduler)
                self._emit(
                    "train_end",
                    global_step=int(state.global_step),
                    max_steps=int(state.max_steps),
                    matched_params=self.matched_params,
                    missing_params=self.missing_params,
                    all_targets_matched=len(self.missing_params) == 0,
                    num_matched_params=len(self.matched_params),
                    num_missing_params=len(self.missing_params),
                    param_deltas=deltas,
                    **scheduler_metadata,
                    **optimizer_state,
                )

        self.finished = True
        self.before.clear()
        return control


@contextmanager
def _install_probe_callback(
    path: Path,
    overwrite: bool,
) -> Iterator[_Probe]:
    """Install the probed Trainer factory before TorchTurbo activation.

    Args:
        path: Destination probe JSONL file.
        overwrite: Whether training may truncate an existing probe file.

    Yields:
        The installed CUDA probe callback.

    Both Trainer caches and the original factory are restored on exit.
    """
    from transformers import TrainerCallback
    from torchturbo.adapters.msswift import trainer as trainer_module
    from torchturbo.adapters.msswift import trainer_factory

    class CudaProbeCallback(_Probe, TrainerCallback):
        """Combine probe methods with the HF Trainer callback interface."""

    probe = CudaProbeCallback(path, overwrite)
    original_factory = trainer_module.make_turbo_seq2seq_trainer
    original_cached_cls = trainer_module._cls
    cache_key = "TurboSeq2SeqTrainer"
    had_factory_cache = cache_key in trainer_factory._cached
    original_factory_cache = trainer_factory._cached.pop(cache_key, None)

    def make_probed_trainer(
        *factory_args: Any,
        **factory_kwargs: Any,
    ) -> type[Seq2SeqTrainer]:
        """Create a Trainer subclass with CUDA probe instrumentation."""
        base_trainer = original_factory(*factory_args, **factory_kwargs)

        class ProbedTurboSeq2SeqTrainer(base_trainer):
            """Collect token counts without synchronizing inside forward."""

            def __init__(
                self,
                *trainer_args: Any,
                **trainer_kwargs: Any,
            ) -> None:
                super().__init__(*trainer_args, **trainer_kwargs)
                self._cuda_probe = probe
                self.add_callback(self._cuda_probe)
                if not any(
                    callback is self._cuda_probe
                    for callback in self.callback_handler.callbacks
                ):
                    raise RuntimeError(
                        "The CUDA probe callback was not attached."
                    )

            def compute_loss(
                self,
                model: Module,
                inputs: dict[str, Any],
                return_outputs: bool = False,
                num_items_in_batch: Tensor | int | None = None,
                **kwargs: Any,
            ) -> Tensor | tuple[Tensor, Any]:
                """Record training tokens before delegating loss computation."""
                if model.training and self._cuda_probe.in_step:
                    self._cuda_probe.record_tokens(inputs)
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                    **kwargs,
                )

        return ProbedTurboSeq2SeqTrainer

    try:
        trainer_module.make_turbo_seq2seq_trainer = make_probed_trainer
        trainer_module._cls = None
        yield probe
    finally:
        trainer_module.make_turbo_seq2seq_trainer = original_factory
        trainer_module._cls = original_cached_cls
        trainer_factory._cached.pop(cache_key, None)
        if had_factory_cache:
            trainer_factory._cached[cache_key] = original_factory_cache


def _run(
    probe_file: Path,
    *,
    overwrite: bool,
    swift_args: Sequence[str],
) -> None:
    """Launch ``scripts/runs/run_swift.py`` with CUDA probe instrumentation."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The run subcommand requires CUDA.")

    # Distributed destination checks require an initialized process group.
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        _check_probe_file(probe_file, overwrite)

    if not _RUN_SWIFT.is_file():
        raise FileNotFoundError(f"Missing Swift launcher: {_RUN_SWIFT}")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)

    original_argv = sys.argv
    original_path = sys.path.copy()
    try:
        sys.path.insert(0, str(_RUN_SWIFT.parent))
        sys.argv = [str(_RUN_SWIFT), *swift_args]

        with _install_probe_callback(probe_file, overwrite) as probe:
            try:
                runpy.run_path(str(_RUN_SWIFT), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
            if not probe.started:
                raise RuntimeError(
                    "Swift exited without invoking the CUDA probe. "
                    "Check the TorchTurbo Trainer factory binding."
                )
            if not probe.finished:
                raise RuntimeError(
                    "Swift exited without completing the CUDA probe."
                )
    finally:
        sys.argv = original_argv
        sys.path[:] = original_path


def _event_name(record: _Row) -> str:
    """Read an event name from a current or legacy probe record."""
    name = record.get("event", record.get("type"))
    if name is None and "step_time_s" in record:
        return "step"
    if not isinstance(name, str):
        raise ValueError("Probe record has no valid event name.")
    return name


def _read_runs(path: Path) -> list[_Run]:
    """Read a JSONL file and validate its training run boundaries."""
    events: list[_Row] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: Invalid JSON.") from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"{path}:{line_number}: Expected a JSON object."
                )
            events.append(record)

    if not events:
        raise ValueError(f"Empty probe file: {path}")

    has_boundaries = any(
        _event_name(record) in ("train_begin", "train_end")
        for record in events
    )
    if not has_boundaries:
        if any(record.get("run_id") is not None for record in events):
            raise ValueError(
                f"{path}: Records with run_id require run boundaries."
            )
        return [_Run(path, {}, events, {})]

    runs: list[_Run] = []
    begin: _Row | None = None
    current: list[_Row] = []

    for record in events:
        event = _event_name(record)
        if event == "train_begin":
            if begin is not None:
                raise ValueError(f"{path}: Nested train_begin event.")
            begin = record
            current = []
            continue

        if begin is None:
            raise ValueError(f"{path}: Event outside a training run: {event}")

        if record.get("run_id") != begin.get("run_id"):
            raise ValueError(
                f"{path}: Missing or inconsistent run_id within a run."
            )

        if event == "train_end":
            runs.append(_Run(path, begin, current, record))
            begin = None
            current = []
        else:
            current.append(record)

    if begin is not None:
        raise ValueError(f"{path}: Missing train_end event.")
    return runs


def _nonnegative_int(value: Any, field: str) -> int:
    """Validate a non-negative integer without truncating fractional floats."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a non-negative integer.")
    if isinstance(value, int) and value >= 0:
        return value
    if (
        isinstance(value, float)
        and math.isfinite(value)
        and value >= 0.0
        and value.is_integer()
    ):
        return int(value)
    raise ValueError(f"{field} must be a non-negative integer.")


def _finite_float(value: Any, field: str) -> float:
    """Validate a finite floating-point measurement."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be numeric.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite.")
    return number


def _memory_aliases(metric: str) -> tuple[str, ...]:
    """Return current and legacy names for a CUDA memory measurement."""
    legacy = metric.replace("peak_", "peak_memory_", 1)
    return (
        f"{metric}_per_rank",
        f"{metric}_by_rank",
        metric,
        legacy,
        f"{legacy}_per_rank",
        f"{legacy}_by_rank",
    )


_MEMORY_ARRAY_KEYS = frozenset(
    key
    for metric in ("peak_allocated_gib", "peak_reserved_gib")
    for key in _memory_aliases(metric)
)


def _validate_world_size(
    record: _Row,
    expected: int | None,
) -> int | None:
    """Validate declared world size and every recognized per-rank array."""
    sizes: list[tuple[str, int]] = []

    if "world_size" in record:
        size = _nonnegative_int(record["world_size"], "world_size")
        sizes.append(("world_size", size))

    for key, value in record.items():
        is_rank_array = key.endswith(("_per_rank", "_by_rank"))
        is_legacy_array = isinstance(value, list) and (
            key.startswith("rank_")
            or key in _MEMORY_ARRAY_KEYS
            or key == "step_times_s"
        )
        if not is_rank_array and not is_legacy_array:
            continue

        if not isinstance(value, list):
            raise ValueError(f"{key} must be a per-rank array.")

        if key == "optimizer_state_per_rank" and any(
            not isinstance(item, dict) for item in value
        ):
            raise ValueError(
                "optimizer_state_per_rank items must be JSON objects."
            )

        sizes.append((key, len(value)))

    if "param_deltas" in record:
        deltas = record["param_deltas"]
        if not isinstance(deltas, dict):
            raise ValueError("param_deltas must be a JSON object.")

        for name, delta in deltas.items():
            if not isinstance(delta, dict):
                raise ValueError(
                    f"param_deltas[{name!r}] must be a JSON object."
                )
            key = "num_sampled_elements_per_rank"
            if key not in delta:
                continue

            counts = delta[key]
            field = f"param_deltas[{name!r}].{key}"
            if not isinstance(counts, list):
                raise ValueError(f"{field} must be a per-rank array.")
            for count in counts:
                _nonnegative_int(count, field)
            sizes.append((field, len(counts)))

    for key, size in sizes:
        if size <= 0:
            raise ValueError(f"{key} must have a positive world size.")
        if expected is None:
            expected = size
        elif expected != size:
            raise ValueError(
                f"Inconsistent world_size or rank array length for {key}: "
                f"expected {expected}, received {size}."
            )
    return expected


def _primary_lr(value: Any) -> float | None:
    """Read the first learning rate from a scalar or parameter group list."""
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    return _finite_float(value, "learning_rate")


def _validated_lrs(
    value: Any,
    field: str,
) -> float | list[float] | None:
    """Validate every learning rate while preserving scalar and list forms."""
    if value is None:
        return None
    if isinstance(value, list):
        return [_finite_float(item, field) for item in value]
    return _finite_float(value, field)


def _memory_array(record: _Row, metric: str) -> list[float] | None:
    """Read current and legacy per-rank CUDA memory measurements."""
    for key in _memory_aliases(metric):
        value = record.get(key)
        if isinstance(value, list):
            return [_finite_float(item, key) for item in value]
    return None


def _validate_step_aggregates(
    record: _Row,
    *,
    step: int,
    duration: float,
    effective: int,
    supervised: int | None,
) -> None:
    """Check step aggregates against available per-rank measurements."""
    if supervised is not None and supervised > effective:
        raise ValueError(
            "num_supervised_tokens exceeds num_effective_tokens."
        )

    if "global_step_per_rank" in record:
        rank_steps = record["global_step_per_rank"]
        if any(
            _nonnegative_int(value, "global_step_per_rank") != step
            for value in rank_steps
        ):
            raise ValueError(
                "global_step does not match global_step_per_rank."
            )

    if "num_microbatches_per_rank" in record:
        microbatches = [
            _nonnegative_int(value, "num_microbatches_per_rank")
            for value in record["num_microbatches_per_rank"]
        ]
        if (
            not microbatches
            or any(value == 0 for value in microbatches)
            or len(set(microbatches)) != 1
        ):
            raise ValueError(
                "num_microbatches_per_rank must contain equal positive counts."
            )

    if "step_time_s_per_rank" in record:
        rank_times = [
            _finite_float(value, "step_time_s_per_rank")
            for value in record["step_time_s_per_rank"]
        ]
        if not rank_times or any(value <= 0.0 for value in rank_times):
            raise ValueError(
                "step_time_s_per_rank must contain positive durations."
            )
        if not math.isclose(
            duration,
            max(rank_times),
            rel_tol=1e-6,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "step_time_s does not match max(step_time_s_per_rank)."
            )

    rank_effective: list[int] | None = None
    if "num_effective_tokens_per_rank" in record:
        rank_effective = [
            _nonnegative_int(value, "num_effective_tokens_per_rank")
            for value in record["num_effective_tokens_per_rank"]
        ]
        if not rank_effective or sum(rank_effective) != effective:
            raise ValueError(
                "num_effective_tokens does not match "
                "sum(num_effective_tokens_per_rank)."
            )

    if "num_supervised_tokens_per_rank" in record:
        rank_supervised = [
            (
                _nonnegative_int(value, "num_supervised_tokens_per_rank")
                if value is not None
                else None
            )
            for value in record["num_supervised_tokens_per_rank"]
        ]
        if not rank_supervised:
            raise ValueError(
                "num_supervised_tokens_per_rank must be non-empty."
            )

        if all(value is not None for value in rank_supervised):
            total_supervised = sum(
                value for value in rank_supervised if value is not None
            )
            if supervised != total_supervised:
                raise ValueError(
                    "num_supervised_tokens does not match "
                    "sum(num_supervised_tokens_per_rank)."
                )

        if rank_effective is not None:
            if len(rank_effective) != len(rank_supervised):
                raise ValueError(
                    "Inconsistent per-rank token count array lengths."
                )
            if any(
                num_supervised is not None
                and num_supervised > num_effective
                for num_effective, num_supervised in zip(
                    rank_effective,
                    rank_supervised,
                )
            ):
                raise ValueError(
                    "num_supervised_tokens_per_rank exceeds "
                    "num_effective_tokens_per_rank."
                )


def _step_row(
    record: _Row,
    logs: _Row,
    *,
    run_index: int,
    run_id: str | None,
    is_warmup: bool,
) -> _Row:
    """Normalize current and legacy step fields into a CSV-ready row."""
    step = _nonnegative_int(record.get("global_step"), "global_step")
    duration = _finite_float(record.get("step_time_s"), "step_time_s")
    if duration <= 0.0:
        raise ValueError("step_time_s must be positive.")

    effective = _nonnegative_int(
        record.get("num_effective_tokens", record.get("effective_tokens")),
        "num_effective_tokens",
    )
    supervised = record.get(
        "num_supervised_tokens",
        record.get("supervised_tokens"),
    )
    if supervised is not None:
        supervised = _nonnegative_int(supervised, "num_supervised_tokens")

    _validate_step_aggregates(
        record,
        step=step,
        duration=duration,
        effective=effective,
        supervised=supervised,
    )

    lr_before = _validated_lrs(
        record.get("lr_before_step"),
        "lr_before_step",
    )
    lr_after = _validated_lrs(
        record.get("lr_after_step"),
        "lr_after_step",
    )

    learning_rate = logs.get("learning_rate")
    if learning_rate is None:
        learning_rate = record.get("learning_rate")
    if learning_rate is None:
        learning_rate = lr_before
    if learning_rate is None:
        learning_rate = record.get("lr")

    loss = logs.get("loss", record.get("loss"))
    grad_norm = logs.get("grad_norm", record.get("grad_norm"))
    mfu = logs.get("mfu", record.get("mfu"))
    z_loss = logs.get("z_loss", record.get("z_loss"))

    return {
        "run_index": run_index,
        "run_id": run_id,
        "global_step": step,
        "is_warmup": is_warmup,
        "loss": _finite_float(loss, "loss") if loss is not None else None,
        "grad_norm": (
            _finite_float(grad_norm, "grad_norm")
            if grad_norm is not None
            else None
        ),
        "learning_rate": _primary_lr(learning_rate),
        "lr_before_step": lr_before,
        "lr_after_step": lr_after,
        "mfu": _finite_float(mfu, "mfu") if mfu is not None else None,
        "z_loss": _finite_float(z_loss, "z_loss") if z_loss is not None else None,
        "step_time_s": duration,
        "num_effective_tokens": effective,
        "num_supervised_tokens": supervised,
        "effective_tokens_per_s": effective / duration,
        "supervised_tokens_per_s": (
            supervised / duration if supervised is not None else None
        ),
        "peak_allocated_gib_per_rank": _memory_array(
            record,
            "peak_allocated_gib",
        ),
        "peak_reserved_gib_per_rank": _memory_array(
            record,
            "peak_reserved_gib",
        ),
    }


def _steady_metrics(rows: Sequence[_Row]) -> _Row:
    """Compute steady-state timing and throughput without fallback data."""
    if not rows:
        return {
            "steady_state_status": "insufficient_data",
            "num_steady_steps": 0,
            **dict.fromkeys(_STEADY_METRICS),
        }

    durations = [row["step_time_s"] for row in rows]
    rates = [row["effective_tokens_per_s"] for row in rows]
    total_time = math.fsum(durations)
    total_effective = sum(row["num_effective_tokens"] for row in rows)
    supervised = [row["num_supervised_tokens"] for row in rows]

    return {
        "steady_state_status": "ok",
        "num_steady_steps": len(rows),
        "step_time_s_mean": statistics.fmean(durations),
        "step_time_s_median": statistics.median(durations),
        "effective_tokens_per_s_mean": statistics.fmean(rates),
        "effective_tokens_per_s_median": statistics.median(rates),
        "aggregate_effective_tokens_per_s": total_effective / total_time,
        "aggregate_supervised_tokens_per_s": (
            sum(supervised) / total_time
            if all(value is not None for value in supervised)
            else None
        ),
    }


def _peak_per_rank(
    rows: Sequence[_Row],
    field: str,
) -> list[float] | None:
    """Compute the maximum recorded memory usage on each rank."""
    arrays = [row[field] for row in rows if row[field] is not None]
    if not arrays:
        return None
    return [max(values) for values in zip(*arrays)]


def _combine_tri_state(values: Sequence[bool | None]) -> bool | None:
    """Combine comparisons with definite mismatches taking precedence.

    Args:
        values: Comparison results, with None indicating missing evidence.

    Returns:
        False if any comparison fails, None if evidence is incomplete,
        and True otherwise.
    """
    if False in values:
        return False
    if None in values:
        return None
    return True


def _known_equal(previous: Any, following: Any) -> bool | None:
    """Compare values while preserving missing evidence as None."""
    if previous is None or following is None:
        return None
    return bool(previous == following)


def _lr_values(record: _Row) -> list[float] | None:
    """Normalize checkpoint learning rates for continuity checks."""
    value = record.get("lr")
    if value is None:
        value = record.get("param_group_lrs")
    if value is None:
        return None
    if not isinstance(value, list):
        value = [value]
    if not value:
        return None
    return [_finite_float(item, "lr") for item in value]


def _lrs_match(
    previous: list[float] | None,
    following: list[float] | None,
) -> bool | None:
    """Compare all available parameter group learning rates."""
    if previous is None or following is None:
        return None
    if len(previous) != len(following):
        return False
    return all(
        math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)
        for left, right in zip(previous, following)
    )


def _rank_optimizer_step(record: _Row) -> int | None:
    """Derive the maximum optimizer step from per-rank summaries."""
    ranks = record.get("optimizer_state_per_rank")
    if not ranks:
        return None

    steps = [
        _nonnegative_int(rank["max_optimizer_step"], "max_optimizer_step")
        for rank in ranks
        if rank.get("max_optimizer_step") is not None
    ]
    return max(steps, default=None)


def _optimizer_step(record: _Row) -> int | None:
    """Read a legacy optimizer step or derive it from per-rank summaries."""
    value = record.get("optimizer_step")
    if value is not None:
        return _nonnegative_int(value, "optimizer_step")
    return _rank_optimizer_step(record)


def _optimizer_steps_match(
    previous: _Row,
    following: _Row,
) -> bool | None:
    """Compare optimizer steps, per-rank ranges, and state coverage.

    Current-format runs require per-rank summaries. A definite mismatch on
    any rank takes precedence over incomplete evidence on another rank.
    """
    previous_step = _optimizer_step(previous)
    following_step = _optimizer_step(following)
    checks: list[bool | None] = [
        _known_equal(previous_step, following_step)
    ]

    for record in (previous, following):
        top_step = record.get("optimizer_step")
        rank_step = _rank_optimizer_step(record)
        if top_step is not None and rank_step is not None:
            checks.append(
                _nonnegative_int(top_step, "optimizer_step") == rank_step
            )

    previous_ranks = previous.get("optimizer_state_per_rank")
    following_ranks = following.get("optimizer_state_per_rank")
    current_format = (
        previous.get("run_id") is not None
        or following.get("run_id") is not None
    )

    if previous_ranks is None or following_ranks is None:
        if current_format:
            checks.append(None)
        return _combine_tri_state(checks)

    if len(previous_ranks) != len(following_ranks):
        checks.append(False)
    if not previous_ranks or not following_ranks:
        checks.append(None)

    fields = (
        "min_optimizer_step",
        "max_optimizer_step",
        "num_state_params",
        "num_params_with_step",
    )
    for left, right in zip(previous_ranks, following_ranks):
        for field in fields:
            if field not in left or field not in right:
                checks.append(None)
                continue

            left_value = left[field]
            right_value = right[field]

            if field in ("min_optimizer_step", "max_optimizer_step"):
                # A rank with no initialized step counters can explicitly
                # report an empty range on both sides of a resume boundary.
                if left_value is None and right_value is None:
                    checks.append(
                        True
                        if left.get("num_params_with_step") == 0
                        and right.get("num_params_with_step") == 0
                        else None
                    )
                    continue

            if left_value is None or right_value is None:
                checks.append(None)
                continue

            checks.append(
                _nonnegative_int(left_value, field)
                == _nonnegative_int(right_value, field)
            )

    return _combine_tri_state(checks)


def _rank_scheduler_match(
    previous: _Row,
    following: _Row,
) -> bool | None:
    """Compare per-rank scheduler epochs and parameter group learning rates."""
    left_ranks = previous.get("optimizer_state_per_rank")
    right_ranks = following.get("optimizer_state_per_rank")
    if left_ranks is None or right_ranks is None:
        return None

    checks: list[bool | None] = []
    if len(left_ranks) != len(right_ranks):
        checks.append(False)
    if not left_ranks or not right_ranks:
        checks.append(None)

    for left, right in zip(left_ranks, right_ranks):
        checks.append(
            _known_equal(
                left.get("scheduler_last_epoch"),
                right.get("scheduler_last_epoch"),
            )
        )
        checks.append(_lrs_match(_lr_values(left), _lr_values(right)))

    return _combine_tri_state(checks)


def _resume_pair(
    previous: _Run,
    following: _Run,
    *,
    pair_index: int,
) -> _Row:
    """Compare consecutive training boundaries and scheduler horizons.

    Current-format runs require optimizer, learning rate, and scheduler
    evidence. Legacy records may omit scheduler-specific fields. An explicitly
    unknown scheduler horizon remains unknown.

    Args:
        previous: Training run preceding the resume.
        following: Training run following the resume.
        pair_index: One-based index of the resume boundary.

    Returns:
        Detailed continuity comparisons, missing evidence, and status.
    """
    end = previous.end
    begin = following.begin

    current_format = (
        previous.begin.get("run_id") is not None
        and begin.get("run_id") is not None
    )
    previous_has_scheduler = end.get(
        "has_scheduler",
        previous.begin.get("has_scheduler"),
    )
    following_has_scheduler = begin.get("has_scheduler")
    no_schedulers = (
        previous_has_scheduler is False
        and following_has_scheduler is False
    )

    previous_max = end.get("max_steps", previous.begin.get("max_steps"))
    following_max = begin.get("max_steps")

    # Only absent keys support the legacy maximum-step fallback.
    previous_horizon = end.get(
        "scheduler_horizon_steps",
        previous.begin.get("scheduler_horizon_steps", previous_max),
    )
    following_horizon = begin.get(
        "scheduler_horizon_steps",
        following_max,
    )
    previous_warmup = end.get(
        "scheduler_warmup_steps",
        previous.begin.get("scheduler_warmup_steps"),
    )
    following_warmup = begin.get("scheduler_warmup_steps")

    max_steps_match = _known_equal(previous_max, following_max)
    scheduler_horizon_match = _known_equal(
        previous_horizon,
        following_horizon,
    )
    scheduler_warmup_match = _known_equal(
        previous_warmup,
        following_warmup,
    )

    horizon_checks = [max_steps_match, scheduler_horizon_match]
    if previous_warmup is not None or following_warmup is not None:
        horizon_checks.append(scheduler_warmup_match)
    strict_horizon_match = _combine_tri_state(horizon_checks)

    previous_lr = _lr_values(end)
    following_lr = _lr_values(begin)
    checks = {
        "global_step_match": _known_equal(
            end.get("global_step"),
            begin.get("global_step"),
        ),
        "optimizer_step_match": _optimizer_steps_match(end, begin),
        "lr_match": _lrs_match(previous_lr, following_lr),
        "scheduler_last_epoch_match": _known_equal(
            end.get("scheduler_last_epoch"),
            begin.get("scheduler_last_epoch"),
        ),
        "rank_scheduler_match": _rank_scheduler_match(end, begin),
        "lr_scheduler_type_match": _known_equal(
            previous.begin.get("lr_scheduler_type"),
            begin.get("lr_scheduler_type"),
        ),
    }

    required_checks = [
        "global_step_match",
        "optimizer_step_match",
        "lr_match",
    ]
    scheduler_checks = (
        "scheduler_last_epoch_match",
        "rank_scheduler_match",
        "lr_scheduler_type_match",
    )
    if current_format and not no_schedulers:
        required_checks.extend(scheduler_checks)

    missing_checks = [
        key for key in required_checks if checks[key] is None
    ]
    failed_checks = [
        key
        for key, value in checks.items()
        if value is False
        and not (no_schedulers and key in scheduler_checks)
    ]

    if (
        previous_has_scheduler is not None
        and following_has_scheduler is not None
        and previous_has_scheduler != following_has_scheduler
    ):
        failed_checks.append("has_scheduler_match")

    if strict_horizon_match is None:
        missing_checks.append("strict_horizon_match")

    if missing_checks or failed_checks:
        status = "failed"
    elif strict_horizon_match is False:
        status = "continuation_only_horizon_changed"
    else:
        status = "passed"

    return {
        "pair_index": pair_index,
        "previous_run_id": previous.begin.get("run_id"),
        "next_run_id": begin.get("run_id"),
        "previous_global_step": end.get("global_step"),
        "next_global_step": begin.get("global_step"),
        "previous_optimizer_step": _optimizer_step(end),
        "next_optimizer_step": _optimizer_step(begin),
        "previous_lr": previous_lr,
        "next_lr": following_lr,
        "previous_max_steps": previous_max,
        "next_max_steps": following_max,
        "previous_has_scheduler": previous_has_scheduler,
        "next_has_scheduler": following_has_scheduler,
        "has_scheduler_match": _known_equal(
            previous_has_scheduler,
            following_has_scheduler,
        ),
        "previous_scheduler_horizon_steps": previous_horizon,
        "next_scheduler_horizon_steps": following_horizon,
        "previous_scheduler_warmup_steps": previous_warmup,
        "next_scheduler_warmup_steps": following_warmup,
        "max_steps_match": max_steps_match,
        "scheduler_horizon_match": scheduler_horizon_match,
        "scheduler_warmup_match": scheduler_warmup_match,
        "strict_horizon_match": strict_horizon_match,
        **checks,
        "missing_checks": missing_checks,
        "failed_checks": failed_checks,
        "status": status,
    }


def _resume_continuity(runs: Sequence[_Run]) -> _Row:
    """Summarize continuity across all consecutive training runs."""
    pairs = [
        _resume_pair(previous, following, pair_index=index)
        for index, (previous, following) in enumerate(
            zip(runs, runs[1:]),
            start=1,
        )
    ]
    if not pairs:
        return {
            "status": "not_applicable",
            "strict_horizon_match": None,
            "num_pairs": 0,
            "pairs": [],
        }

    statuses = {pair["status"] for pair in pairs}
    horizons = [pair["strict_horizon_match"] for pair in pairs]
    if "failed" in statuses:
        status = "failed"
    elif "continuation_only_horizon_changed" in statuses:
        status = "continuation_only_horizon_changed"
    else:
        status = "passed"

    return {
        "status": status,
        "strict_horizon_match": _combine_tri_state(horizons),
        "num_pairs": len(pairs),
        "pairs": pairs,
    }


def _collect_logs(events: Sequence[_Row]) -> dict[int, _Row]:
    """Collect Trainer log fields keyed by optimizer global step."""
    result: dict[int, _Row] = {}
    for record in events:
        if _event_name(record) not in ("log", "trainer_log"):
            continue
        step = _nonnegative_int(record.get("global_step"), "global_step")
        values = record.get("logs", record)
        if not isinstance(values, dict):
            raise ValueError("Trainer logs must be a JSON object.")
        metrics = result.setdefault(step, {})
        for key in _LOG_FIELDS:
            if key in values and values[key] is not None:
                metrics[key] = values[key]
    return result


def _write_outputs(
    output_dir: Path,
    rows: Sequence[_Row],
    summary: _Row,
) -> None:
    """Stage both output files and atomically replace each destination.

    Both temporary files are fully written and closed before replacement.
    Each individual replacement is atomic. The two replacements are separate
    filesystem operations.

    Args:
        output_dir: Directory receiving the normalized output files.
        rows: Validated CSV rows.
        summary: Validated baseline summary.
    """
    summary_text = json.dumps(
        summary,
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    with ExitStack() as cleanup:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_dir,
            prefix=".loss_curve.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            csv_path = Path(stream.name)
            cleanup.callback(csv_path.unlink, missing_ok=True)

            writer = csv.DictWriter(
                stream,
                fieldnames=_CSV_FIELDS,
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        key: (
                            json.dumps(value, allow_nan=False)
                            if isinstance(value, list)
                            else value
                        )
                        for key, value in row.items()
                    }
                )

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_dir,
            prefix=".baseline_summary.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            json_path = Path(stream.name)
            cleanup.callback(json_path.unlink, missing_ok=True)
            stream.write(summary_text + "\n")

        os.replace(csv_path, output_dir / "loss_curve.csv")
        os.replace(json_path, output_dir / "baseline_summary.json")


def summarize_probe_files(
    jsonl_paths: Sequence[Path | str],
    *,
    warmup_steps: int,
    output_dir: Path | str,
) -> _Row:
    """Validate and summarize probe files in chronological input order.

    Warmup exclusion applies independently to the first ``warmup_steps``
    recorded optimizer steps of each run. Legacy ``effective_tokens`` fields
    are normalized to ``num_effective_tokens``.

    Args:
        jsonl_paths: Probe files ordered by training chronology.
        warmup_steps: Number of initial optimizer steps to exclude per run.
        output_dir: Directory receiving ``loss_curve.csv`` and
            ``baseline_summary.json``.

    Returns:
        The validated baseline summary dictionary.

    Raises:
        ValueError: If run boundaries, global steps, rank arrays, or
            measurements are invalid.
        OSError: If an input file cannot be read or an output cannot be
            written.
    """
    warmup_steps = _nonnegative_int(warmup_steps, "warmup_steps")
    if not jsonl_paths:
        raise ValueError("At least one probe file is required.")

    paths = [Path(path) for path in jsonl_paths]
    runs = [run for path in paths for run in _read_runs(path)]
    if not runs:
        raise ValueError("No training runs were found.")
    if len(runs) > 1 and any(not run.begin for run in runs):
        raise ValueError(
            "A boundary-free legacy file must be summarized on its own."
        )

    seen_run_ids: set[str] = set()
    world_size: int | None = None
    previous_step: int | None = None
    rows: list[_Row] = []
    run_summaries: list[_Row] = []

    for run_index, run in enumerate(runs, start=1):
        run_id = run.begin.get("run_id")
        if run_id is not None:
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("run_id must be a non-empty string.")
            if run_id in seen_run_ids:
                raise ValueError(f"Duplicate run_id: {run_id}")
            seen_run_ids.add(run_id)

        world_size = _validate_world_size(run.begin, world_size)
        world_size = _validate_world_size(run.end, world_size)

        sp_size = run.begin.get("sp_size")
        if sp_size is not None and sp_size != 1:
            raise ValueError(
                "World-summed token accounting requires sp_size == 1."
            )

        bounded = bool(run.begin)
        previous_run_step = (
            _nonnegative_int(
                run.begin.get("global_step"),
                "train_begin.global_step",
            )
            if bounded
            else None
        )

        logs = _collect_logs(run.events)
        run_rows: list[_Row] = []

        for record in run.events:
            event = _event_name(record)
            world_size = _validate_world_size(record, world_size)

            if event in ("log", "trainer_log"):
                continue
            if event not in ("step", "step_end", "train_step"):
                raise ValueError(
                    f"{run.path}: Unsupported probe event: {event}"
                )

            step = _nonnegative_int(record.get("global_step"), "global_step")
            if previous_step is not None and step <= previous_step:
                raise ValueError(
                    "global_step must be strictly increasing across all "
                    f"step records. Received {step} after {previous_step}."
                )

            if previous_run_step is not None:
                expected_step = previous_run_step + 1
                if step != expected_step:
                    if not run_rows:
                        raise ValueError(
                            "The first recorded step must follow "
                            "train_begin.global_step exactly. "
                            f"Expected {expected_step}, received {step}."
                        )
                    raise ValueError(
                        "Recorded global_step values must be consecutive "
                        f"within each run. Expected {expected_step}, "
                        f"received {step}."
                    )

            previous_step = step
            if bounded:
                previous_run_step = step

            embedded_logs = record.get("logs", {})
            if not isinstance(embedded_logs, dict):
                raise ValueError("Embedded Trainer logs must be an object.")
            merged_logs = {**embedded_logs, **logs.get(step, {})}

            row = _step_row(
                record,
                merged_logs,
                run_index=run_index,
                run_id=run_id,
                is_warmup=len(run_rows) < warmup_steps,
            )
            run_rows.append(row)
            rows.append(row)

        if not run_rows:
            raise ValueError(
                f"{run.path}: Training run {run_index} has no step records."
            )

        if "global_step" in run.end:
            end_step = _nonnegative_int(
                run.end["global_step"],
                "train_end.global_step",
            )
            if end_step != run_rows[-1]["global_step"]:
                raise ValueError(
                    "train_end.global_step does not match "
                    "the final recorded optimizer step."
                )

        num_matched_params = run.end.get("num_matched_params")
        if num_matched_params is not None:
            num_matched_params = _nonnegative_int(
                num_matched_params,
                "train_end.num_matched_params",
            )

        param_update_status = (
            "insufficient_evidence"
            if bounded and num_matched_params == 0
            else "ok"
        )

        run_steady = [row for row in run_rows if not row["is_warmup"]]
        run_summaries.append(
            {
                "run_index": run_index,
                "run_id": run_id,
                "source_file": str(run.path),
                "num_steps": len(run_rows),
                "first_global_step": run_rows[0]["global_step"],
                "last_global_step": run_rows[-1]["global_step"],
                "warmup_steps_requested": warmup_steps,
                "warmup_steps_excluded_actual": len(run_rows) - len(run_steady),
                "param_update_status": param_update_status,
                "train_begin": run.begin or None,
                "train_end": run.end or None,
                **_steady_metrics(run_steady),
            }
        )

    steady = [row for row in rows if not row["is_warmup"]]
    losses = [row["loss"] for row in rows if row["loss"] is not None]
    param_update_status = (
        "insufficient_evidence"
        if any(
            run_summary["param_update_status"] == "insufficient_evidence"
            for run_summary in run_summaries
        )
        else "ok"
    )

    summary = {
        "num_runs": len(runs),
        "num_steps": len(rows),
        "world_size": world_size,
        "first_global_step": rows[0]["global_step"],
        "last_global_step": rows[-1]["global_step"],
        "warmup_steps_requested": warmup_steps,
        "warmup_steps_excluded_actual": len(rows) - len(steady),
        "warmup_policy": "first_steps_of_each_run",
        "num_logged_losses": len(losses),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "peak_allocated_gib_per_rank": _peak_per_rank(
            rows,
            "peak_allocated_gib_per_rank",
        ),
        "peak_reserved_gib_per_rank": _peak_per_rank(
            rows,
            "peak_reserved_gib_per_rank",
        ),
        "param_update_status": param_update_status,
        "resume_continuity": _resume_continuity(runs),
        "runs": run_summaries,
        **_steady_metrics(steady),
    }
    _write_outputs(Path(output_dir), rows, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    """Build the CUDA probe command-line interface."""
    parser = argparse.ArgumentParser(
        description="Measure CUDA SFT training or summarize probe files."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run_p = commands.add_parser(
        "run",
        help="Launch Swift training with CUDA instrumentation.",
    )
    run_p.add_argument(
        "--probe-file",
        type=Path,
        required=True,
        help="Destination JSONL file.",
    )
    run_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Truncate an existing probe file when training begins.",
    )
    run_p.add_argument(
        "swift_args",
        nargs=argparse.REMAINDER,
        help="Swift arguments following the -- separator.",
    )

    sum_p = commands.add_parser(
        "summarize",
        help="Validate and summarize probe JSONL files.",
    )
    sum_p.add_argument(
        "--probe-files",
        type=Path,
        nargs="+",
        required=True,
        help="Input probe JSONL files in chronological order.",
    )
    sum_p.add_argument(
        "--warmup-steps",
        type=int,
        default=10,
        help="Number of initial steps to exclude from each run.",
    )
    sum_p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for loss_curve.csv and baseline_summary.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Execute a CUDA measurement or CPU-compatible summarization.

    Args:
        argv: Optional command-line arguments excluding the program name.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        swift_args = args.swift_args
        if not swift_args or swift_args[0] != "--":
            parser.error("The run subcommand requires a -- separator.")
        if len(swift_args) == 1:
            parser.error("Swift training arguments are required after --.")
        _run(
            args.probe_file,
            overwrite=args.overwrite,
            swift_args=swift_args[1:],
        )
        return

    summary = summarize_probe_files(
        args.probe_files,
        warmup_steps=args.warmup_steps,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
