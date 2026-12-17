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
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import runpy
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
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
_T = TypeVar("_T")


class _Run(NamedTuple):
    """Represent one complete or legacy probe run."""

    path: Path
    begin: _Row
    events: list[_Row]
    end: _Row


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


def _package_version(distribution: str) -> str | None:
    """Return an installed distribution version when available."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _git_metadata() -> _Row:
    """Read the repository revision and working tree status."""

    def read_git(*args: str) -> str:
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
) -> Tensor:
    """Copy a deterministic strided sample of a local parameter shard."""
    import torch
    from torch.distributed.tensor import DTensor

    if max_samples <= 0:
        raise ValueError("max_samples must be positive.")

    local = param.detach()
    if isinstance(local, DTensor):
        local = local.to_local()

    flat = local.reshape(-1)
    step = max(1, (flat.numel() + max_samples - 1) // max_samples)
    return flat[::step][:max_samples].to(
        device="cpu",
        dtype=torch.float32,
        copy=True,
    )


def _snapshot_representative_params(
    model: Module,
) -> tuple[dict[str, Tensor], dict[str, str], list[str]]:
    """Snapshot representative trainable parameters on the local rank.

    Args:
        model: Trainer model exposing named parameters.

    Returns:
        CPU samples keyed by parameter name, matched target names, and
        missing target names.

    Raises:
        RuntimeError: If ranks select different parameter names.
    """
    matched_params: dict[str, str] = {}
    samples: dict[str, Tensor] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        for target, names in _PARAM_TARGETS.items():
            if target in matched_params:
                continue
            if name in names:
                matched_params[target] = name
                samples[name] = _local_sample(param)
        if len(matched_params) == len(_PARAM_TARGETS):
            break

    selections = _gather(matched_params)
    if any(selection != matched_params for selection in selections):
        raise RuntimeError(
            "Representative parameter names differ across ranks."
        )

    missing_params = [
        target for target in _PARAM_TARGETS if target not in matched_params
    ]
    return samples, matched_params, missing_params


def _compute_param_deltas(
    model: Module,
    before: dict[str, Tensor],
) -> dict[str, _Row]:
    """Compute maximum local sampled absolute and relative deltas across ranks.

    Each rank normalizes its own sampled L2 delta against its own sampled
    baseline before MAX reduction across ranks.

    Args:
        model: Model after training.
        before: Local CPU samples captured at training begin.

    Returns:
        Per-parameter sampled deltas and sample counts.

    Raises:
        FloatingPointError: If a sample or derived metric is non-finite.
        RuntimeError: If a parameter disappears or changes sample shape.
    """
    import torch
    import torch.distributed as dist

    if not before:
        return {}

    names = sorted(before)
    current = dict(model.named_parameters())
    local_values: list[list[float]] = []
    local_counts: list[int] = []
    invalid: list[str] = []
    incompatible: list[str] = []

    for name in names:
        before_slice = before[name]
        if name not in current:
            incompatible.append(name)
            local_values.append([0.0, 0.0])
            local_counts.append(0)
            continue

        after_slice = _local_sample(current[name])
        local_counts.append(after_slice.numel())
        if before_slice.shape != after_slice.shape:
            incompatible.append(name)
            local_values.append([0.0, 0.0])
            continue

        diff = float(
            torch.linalg.vector_norm(
                after_slice - before_slice, dtype=torch.float64
            ).item()
        )
        base = float(
            torch.linalg.vector_norm(before_slice, dtype=torch.float64).item()
        )
        # Normalize locally before reducing absolute and relative deltas with MAX.
        local_rel_delta = diff / (base + 1e-8)

        if (
            not bool(torch.isfinite(before_slice).all().item())
            or not bool(torch.isfinite(after_slice).all().item())
            or not math.isfinite(diff)
            or not math.isfinite(base)
            or not math.isfinite(local_rel_delta)
        ):
            invalid.append(name)

        local_values.append([diff, local_rel_delta])

    checks = _gather((invalid, incompatible, local_counts))
    invalid_by_rank = {
        rank: check[0] for rank, check in enumerate(checks) if check[0]
    }
    incompatible_by_rank = {
        rank: check[1] for rank, check in enumerate(checks) if check[1]
    }

    if invalid_by_rank:
        raise FloatingPointError(
            f"Non-finite sampled parameter metrics: {invalid_by_rank}"
        )
    if incompatible_by_rank:
        raise RuntimeError(
            "Missing parameters or changed sample shapes: "
            f"{incompatible_by_rank}"
        )

    if dist.is_initialized():
        reduce_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        values = torch.tensor(
            local_values,
            dtype=torch.float64,
            device=reduce_device,
        )
        dist.all_reduce(values, op=dist.ReduceOp.MAX)
        local_values = values.cpu().tolist()

    result: dict[str, _Row] = {}
    for index, name in enumerate(names):
        sampled_delta_l2, sampled_rel_delta = local_values[index]
        counts = [check[2][index] for check in checks]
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

    if isinstance(optimizer, torch.optim.Optimizer):
        inner = optimizer
    else:
        from accelerate.optimizer import AcceleratedOptimizer

        if not isinstance(optimizer, AcceleratedOptimizer):
            raise TypeError(
                f"Unsupported optimizer type: {type(optimizer).__name__}"
            )
        inner = optimizer.optimizer

    if not isinstance(inner, torch.optim.Optimizer):
        raise TypeError(
            "The wrapped optimizer must be a torch.optim.Optimizer."
        )
    return inner


def _unwrap_scheduler(lr_scheduler: Any) -> Any:
    """Resolve an Accelerate scheduler to its underlying scheduler."""
    if lr_scheduler is None:
        return None
    from accelerate.scheduler import AcceleratedScheduler

    if isinstance(lr_scheduler, AcceleratedScheduler):
        return lr_scheduler.scheduler
    return lr_scheduler


def _scheduler_lrs(lr_scheduler: Any) -> list[float] | None:
    """Read scheduler learning rates when a scheduler is available."""
    scheduler = _unwrap_scheduler(lr_scheduler)
    if scheduler is None:
        return None
    return [float(lr) for lr in scheduler.get_last_lr()]


def _optimizer_state(
    optimizer: object,
    lr_scheduler: Any,
) -> _Row:
    """Collect optimizer and scheduler state from every rank."""
    inner = _unwrap_optimizer(optimizer)
    scheduler = _unwrap_scheduler(lr_scheduler)

    steps = [
        int(param_state["step"])
        for param_state in inner.state.values()
        if "step" in param_state and param_state["step"] is not None
    ]
    param_group_lrs = [float(group["lr"]) for group in inner.param_groups]
    if not all(math.isfinite(lr) for lr in param_group_lrs):
        raise FloatingPointError("Non-finite optimizer learning rate.")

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
    states = _gather(local_state)
    max_steps = [
        rank_state["max_optimizer_step"]
        for rank_state in states
        if rank_state["max_optimizer_step"] is not None
    ]
    return {
        "optimizer_state_per_rank": states,
        "optimizer_step": max(max_steps, default=None),
        "scheduler_last_epoch": scheduler_last_epoch,
        "param_group_lrs": param_group_lrs,
        "lr": param_group_lrs,
    }


class _Probe:
    """Record CUDA measurements through Trainer callback methods."""

    def __init__(self, path: Path, overwrite: bool) -> None:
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

        self.before: dict[str, Tensor] = {}
        self.matched_params: dict[str, str] = {}
        self.missing_params: list[str] = []

    def _emit(self, event: str, **fields: Any) -> None:
        """Write one complete event from rank 0."""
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
        """Accumulate device-side token counts for one microbatch."""
        cu = inputs.get("cu_seq_lens_q")
        if cu is not None:
            if cu.ndim != 1 or cu.numel() == 0:
                raise ValueError(
                    "cu_seq_lens_q must be a non-empty 1D tensor."
                )
            self.step_token_tensors.append(cu[-1].detach())
        else:
            attention_mask = inputs.get("attention_mask")
            if attention_mask is None:
                raise ValueError(
                    "Token accounting requires cu_seq_lens_q or attention_mask."
                )
            if attention_mask.ndim != 2:
                raise ValueError(
                    "Unpacked token accounting requires a 2D attention_mask."
                )
            self.step_token_tensors.append(attention_mask.detach().ne(0).sum())

        labels = inputs.get("labels")
        if labels is not None:
            if labels.ndim != 2:
                raise ValueError(
                    "Supervised token accounting requires 2D labels."
                )
            self.step_supervised_tensors.append(
                labels.detach()[:, 1:].ne(-100).sum()
            )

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
        from torchturbo.adapters.msswift import engine_registry

        if self.started:
            raise RuntimeError("The CUDA probe was attached more than once.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for probe training.")

        engine = engine_registry.get_engine()
        sp_size = int(engine.config.parallel_plan.sp_size)
        ep_size = int(engine.config.parallel_plan.ep_size)
        if sp_size != 1:
            raise ValueError(
                "World-summed token accounting requires sp_size == 1. "
                f"Received sp_size={sp_size}."
            )

        self.is_primary = not dist.is_initialized() or dist.get_rank() == 0
        self.world_size = (
            dist.get_world_size() if dist.is_initialized() else 1
        )
        if self.world_size != int(os.environ.get("WORLD_SIZE", "1")):
            raise RuntimeError(
                "The initialized world size differs from WORLD_SIZE."
            )
        if self.is_primary:
            self.path.parent.mkdir(parents=True, exist_ok=True)

        optimizer_state = _optimizer_state(
            kwargs["optimizer"],
            kwargs["lr_scheduler"],
        )
        (
            self.before,
            self.matched_params,
            self.missing_params,
        ) = _snapshot_representative_params(kwargs["model"])
        runtime = _runtime_metadata(args) if self.is_primary else {}

        self._emit(
            "train_begin",
            global_step=int(state.global_step),
            max_steps=int(state.max_steps),
            scheduler_horizon_steps=int(state.max_steps),
            sp_size=sp_size,
            ep_size=ep_size,
            token_accounting="world_sum_sp_size_1",
            **runtime,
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

        if not self.started or self.finished or self.in_step:
            raise RuntimeError("Invalid CUDA probe step boundary.")

        self.step_token_tensors.clear()
        self.step_supervised_tensors.clear()
        self.lr_before_step = _scheduler_lrs(kwargs["lr_scheduler"])

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.in_step = True
        self.step_start = time.perf_counter()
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

        if not self.in_step:
            raise RuntimeError("Missing CUDA probe step_begin event.")

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.step_start
        self.in_step = False

        peak_allocated = torch.cuda.max_memory_allocated() / _GIB
        peak_reserved = torch.cuda.max_memory_reserved() / _GIB

        # Scalar extraction runs only after the timed CUDA synchronization.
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

        local = {
            "step_time_s": elapsed,
            "peak_allocated_gib": peak_allocated,
            "peak_reserved_gib": peak_reserved,
            "num_microbatches": len(self.step_token_tensors),
            "num_effective_tokens": num_effective_tokens,
            "num_supervised_tokens": num_supervised_tokens,
        }
        ranks = _gather(local)

        if any(rank["num_microbatches"] == 0 for rank in ranks):
            raise RuntimeError(
                "The probed Trainer did not record a training microbatch."
            )
        if any(
            not math.isfinite(rank["step_time_s"])
            or rank["step_time_s"] <= 0.0
            for rank in ranks
        ):
            raise FloatingPointError("Invalid optimizer step duration.")
        if any(rank["num_effective_tokens"] < 0 for rank in ranks):
            raise ValueError("Negative effective token count.")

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

        self._emit(
            "step",
            global_step=int(state.global_step),
            step_time_s=step_time_s,
            num_effective_tokens=effective,
            num_supervised_tokens=supervised,
            effective_tokens_per_s=effective / step_time_s,
            supervised_tokens_per_s=(
                supervised / step_time_s if supervised is not None else None
            ),
            lr_before_step=self.lr_before_step,
            lr_after_step=_scheduler_lrs(kwargs["lr_scheduler"]),
            **per_rank,
        )
        self.step_token_tensors.clear()
        self.step_supervised_tensors.clear()
        return control

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> TrainerControl:
        """Record Trainer metrics aligned by optimizer global step."""
        if not self.started or self.finished or not logs:
            return control

        metrics = {
            key: float(logs[key])
            for key in ("loss", "learning_rate", "grad_norm", "mfu", "z_loss")
            if key in logs and logs[key] is not None
        }
        if metrics:
            self._emit("log", global_step=int(state.global_step), **metrics)
        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Record final optimizer state and sampled parameter updates."""
        if not self.started or self.finished or self.in_step:
            raise RuntimeError("Invalid CUDA probe train_end boundary.")

        optimizer_state = _optimizer_state(
            kwargs["optimizer"],
            kwargs["lr_scheduler"],
        )
        deltas = _compute_param_deltas(kwargs["model"], self.before)
        self._emit(
            "train_end",
            global_step=int(state.global_step),
            max_steps=int(state.max_steps),
            scheduler_horizon_steps=int(state.max_steps),
            matched_params=self.matched_params,
            missing_params=self.missing_params,
            all_targets_matched=len(self.missing_params) == 0,
            num_matched_params=len(self.matched_params),
            num_missing_params=len(self.missing_params),
            param_deltas=deltas,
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
    """Install the probed Trainer factory before TorchTurbo activation."""
    from transformers import TrainerCallback
    from torchturbo.adapters.msswift import trainer as trainer_module

    class CudaProbeCallback(_Probe, TrainerCallback):
        """Combine probe methods with the HF Trainer callback interface."""

    probe = CudaProbeCallback(path, overwrite)
    original_factory = trainer_module.make_turbo_seq2seq_trainer
    original_cached_cls = trainer_module._cls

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

    trainer_module.make_turbo_seq2seq_trainer = make_probed_trainer
    trainer_module._cls = None
    try:
        yield probe
    finally:
        trainer_module.make_turbo_seq2seq_trainer = original_factory
        trainer_module._cls = original_cached_cls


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

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0 and probe_file.exists():
        if not probe_file.is_file():
            raise ValueError(f"Invalid probe file: {probe_file}")
        if not overwrite and probe_file.stat().st_size != 0:
            raise FileExistsError(
                f"Probe file is not empty: {probe_file}. "
                "Use --overwrite or choose a new file."
            )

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
        if record.get("run_id", begin.get("run_id")) != begin.get("run_id"):
            raise ValueError(f"{path}: Inconsistent run_id within a run.")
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
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite.")
    return number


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
            or key
            in (
                "peak_allocated_gib",
                "peak_reserved_gib",
                "peak_memory_allocated_gib",
                "peak_memory_reserved_gib",
                "step_times_s",
            )
        )
        if not is_rank_array and not is_legacy_array:
            continue
        if not isinstance(value, list):
            raise ValueError(f"{key} must be a per-rank array.")
        sizes.append((key, len(value)))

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


def _memory_array(record: _Row, metric: str) -> list[float] | None:
    """Read current and legacy per-rank CUDA memory measurements."""
    for key in (
        f"{metric}_per_rank",
        f"{metric}_by_rank",
        metric,
        metric.replace("peak_", "peak_memory_"),
    ):
        value = record.get(key)
        if isinstance(value, list):
            return [_finite_float(item, key) for item in value]
    return None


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

    lr_before = record.get("lr_before_step")
    lr_after = record.get("lr_after_step")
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


def _optimizer_step(record: _Row) -> int | None:
    """Read a legacy optimizer step or derive it from per-rank summaries."""
    value = record.get("optimizer_step")
    if value is not None:
        return _nonnegative_int(value, "optimizer_step")
    ranks = record.get("optimizer_state_per_rank")
    if not ranks:
        return None
    steps = [
        _nonnegative_int(rank["max_optimizer_step"], "max_optimizer_step")
        for rank in ranks
        if rank.get("max_optimizer_step") is not None
    ]
    return max(steps, default=None)


def _optimizer_steps_match(
    previous: _Row,
    following: _Row,
) -> bool | None:
    """Compare per-rank optimizer step ranges and state coverage."""
    previous_step = _optimizer_step(previous)
    following_step = _optimizer_step(following)
    if previous_step is None or following_step is None:
        return None
    if previous_step != following_step:
        return False

    previous_ranks = previous.get("optimizer_state_per_rank")
    following_ranks = following.get("optimizer_state_per_rank")
    if previous_ranks is None or following_ranks is None:
        return True
    if len(previous_ranks) != len(following_ranks):
        return False

    fields = (
        "min_optimizer_step",
        "max_optimizer_step",
        "num_state_params",
        "num_params_with_step",
    )
    for left, right in zip(previous_ranks, following_ranks):
        for field in fields:
            if field not in left or field not in right:
                return None
            if left[field] != right[field]:
                return False
    return True


def _rank_scheduler_match(
    previous: _Row,
    following: _Row,
) -> bool | None:
    """Compare per-rank scheduler epochs and parameter group learning rates."""
    left_ranks = previous.get("optimizer_state_per_rank")
    right_ranks = following.get("optimizer_state_per_rank")
    if left_ranks is None or right_ranks is None:
        return None
    if len(left_ranks) != len(right_ranks):
        return False
    for left, right in zip(left_ranks, right_ranks):
        left_epoch = left.get("scheduler_last_epoch")
        right_epoch = right.get("scheduler_last_epoch")
        if left_epoch is None or right_epoch is None:
            return None
        if left_epoch != right_epoch:
            return False
        match = _lrs_match(_lr_values(left), _lr_values(right))
        if match is not True:
            return match
    return True


def _known_equal(previous: Any, following: Any) -> bool | None:
    """Compare values while preserving missing evidence as None."""
    if previous is None or following is None:
        return None
    return bool(previous == following)


def _resume_pair(
    previous: _Run,
    following: _Run,
    *,
    pair_index: int,
) -> _Row:
    """Compare consecutive training boundaries and scheduler horizons."""
    end = previous.end
    begin = following.begin

    previous_max = end.get("max_steps", previous.begin.get("max_steps"))
    following_max = begin.get("max_steps")
    previous_horizon = end.get(
        "scheduler_horizon_steps",
        previous.begin.get("scheduler_horizon_steps", previous_max),
    )
    following_horizon = begin.get("scheduler_horizon_steps", following_max)

    max_steps_match = _known_equal(previous_max, following_max)
    scheduler_horizon_match = _known_equal(previous_horizon, following_horizon)
    if False in (max_steps_match, scheduler_horizon_match):
        strict_horizon_match: bool | None = False
    elif None in (max_steps_match, scheduler_horizon_match):
        strict_horizon_match = None
    else:
        strict_horizon_match = True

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

    required_checks = (
        "global_step_match",
        "optimizer_step_match",
        "lr_match",
    )
    missing_checks = [key for key in required_checks if checks[key] is None]
    failed_checks = [key for key, value in checks.items() if value is False]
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
        "previous_scheduler_horizon_steps": previous_horizon,
        "next_scheduler_horizon_steps": following_horizon,
        "max_steps_match": max_steps_match,
        "scheduler_horizon_match": scheduler_horizon_match,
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

    if False in horizons:
        strict_horizon_match: bool | None = False
    elif None in horizons:
        strict_horizon_match = None
    else:
        strict_horizon_match = True

    return {
        "status": status,
        "strict_horizon_match": strict_horizon_match,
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
        for key in ("loss", "learning_rate", "grad_norm", "mfu", "z_loss"):
            if key in values and values[key] is not None:
                metrics[key] = values[key]
    return result


def _write_outputs(
    output_dir: Path,
    rows: Sequence[_Row],
    summary: _Row,
) -> None:
    """Write normalized loss_curve.csv and validated baseline_summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_text = json.dumps(
        summary,
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
    )
    with (output_dir / "loss_curve.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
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

    with (output_dir / "baseline_summary.json").open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as stream:
        stream.write(summary_text + "\n")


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
    """
    _nonnegative_int(warmup_steps, "warmup_steps")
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

        logs = _collect_logs(run.events)
        run_rows: list[_Row] = []
        for record in run.events:
            event = _event_name(record)
            if event in ("log", "trainer_log"):
                world_size = _validate_world_size(record, world_size)
                continue
            if event not in ("step", "step_end", "train_step"):
                raise ValueError(
                    f"{run.path}: Unsupported probe event: {event}"
                )

            world_size = _validate_world_size(record, world_size)
            step = _nonnegative_int(record.get("global_step"), "global_step")
            if previous_step is not None and step <= previous_step:
                raise ValueError(
                    "global_step must be strictly increasing across all "
                    f"step records. Received {step} after {previous_step}."
                )
            if not run_rows and "global_step" in run.begin:
                begin_step = _nonnegative_int(
                    run.begin["global_step"],
                    "train_begin.global_step",
                )
                if step <= begin_step:
                    raise ValueError(
                        "The first recorded step must follow "
                        "train_begin.global_step."
                    )
            previous_step = step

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
                "train_begin": run.begin or None,
                "train_end": run.end or None,
                **_steady_metrics(run_steady),
            }
        )

    steady = [row for row in rows if not row["is_warmup"]]
    losses = [row["loss"] for row in rows if row["loss"] is not None]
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
