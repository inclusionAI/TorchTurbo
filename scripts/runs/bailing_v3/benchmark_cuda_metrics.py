"""Capture per-rank SFT measurements and compare repeated runs."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import cache, wraps
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import time
from typing import Any


def make_utilization_estimator(
    model_config: Path, engine_config: Path, peak_bf16_tflops: float,
) -> Callable[[list[dict[str, Any]], float], dict[str, float]]:
    """Estimate Bailing Hybrid MFU and HFU using the training configuration."""
    import yaml

    from torchturbo.engine.config import EngineConfig
    from torchturbo.engine.metrics.flops import ComputeProfile
    from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import BailingMoeV3Config
    from torchturbo.models.bailing_hybrid.mfu import BailingMoeV3Flops

    if not math.isfinite(peak_bf16_tflops) or peak_bf16_tflops <= 0:
        raise ValueError("The dense BF16 peak must be positive and finite.")
    model_to_load = json.loads(model_config.read_text())
    if model_to_load.get("model_type") != "bailing_hybrid":
        raise ValueError("The FLOP recipe requires a Bailing Hybrid model.")
    model = BailingMoeV3Config.from_dict(model_to_load)
    engine = EngineConfig.from_dict(yaml.safe_load(engine_config.read_text())["engine_config"])
    if engine.mtp.enabled or model.num_nextn_predict_layers != 0:
        raise ValueError("The CUDA full-SFT recipe expects next-token training with MTP disabled.")
    recompute = engine.activation_checkpointing.enabled

    @cache
    def forward_flops(segments: tuple[int, ...]) -> int:
        profile = ComputeProfile(
            batch_size=1,
            seq_length=sum(segments),
            seq_segments=list(segments),
            gradient_checkpointing=recompute,
        )
        return sum(component.fwd_flops for component in BailingMoeV3Flops(model, profile).components())

    def estimate(reports: list[dict[str, Any]], seconds: float) -> dict[str, float]:
        forward = sum(
            forward_flops(tuple(row["segments"]))
            for report in reports
            for row in report["steps"]
        )
        capacity = len(reports) * peak_bf16_tflops * 1e12 * seconds
        return {
            "peak_bf16_tflops_per_gpu": peak_bf16_tflops,
            "estimated_mfu": 3 * forward / capacity,
            "estimated_hfu": (4 if recompute else 3) * forward / capacity,
        }

    return estimate


def register_swift_callback() -> None:
    import torch
    import torch.distributed as dist
    from swift.callbacks import TrainerCallback, callbacks_map

    from torchturbo.adapters.msswift.engine_registry import get_engine

    class CudaBenchmark(TrainerCallback):
        """Record peak memory and optimizer-step intervals after warmup."""

        def __init__(self, args: Any, trainer: Any) -> None:
            super().__init__(args, trainer)
            self.warmup = int(os.environ["TORCHTURBO_BENCHMARK_WARMUP"])
            self.num_steps = int(os.environ["TORCHTURBO_BENCHMARK_STEPS"])
            self.output = Path(os.environ["TORCHTURBO_BENCHMARK_DIR"])
            self.rank = dist.get_rank()
            self.device = torch.cuda.current_device()
            self.previous_end = None
            self.segments: list[int] = []
            self.steps: list[dict[str, Any]] = []
            self.initial_memory: dict[str, int] = {}
            self.window_memory: dict[str, int] = {}
            self.training_step = trainer.training_step
            self.input_digest = hashlib.sha256()

        def _peak_memory(self) -> dict[str, int]:
            return {
                "allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            }

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            engine = get_engine()
            if engine.get_sp_info()["sp_size"] != 1 or engine.get_ep_info()["ep_size"] != 1:
                raise ValueError("This benchmark counts distinct batches on DP ranks only.")
            if self.warmup < 1 or self.num_steps < 1 or state.global_step != 0:
                raise ValueError("A fresh run and positive warmup and measurement lengths are required.")
            if state.max_steps != self.warmup + self.num_steps:
                raise ValueError("The training horizon must equal warmup plus measured steps.")
            torch.cuda.synchronize(self.device)
            self.initial_memory = self._peak_memory()

            @wraps(self.training_step)
            def training_step(model: Any, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
                for key in ("input_ids", "labels", "loss_scale", "cu_seq_lens_q"):
                    tensor = inputs.get(key)
                    if tensor is None:
                        continue
                    if tensor.device.type != "cpu":
                        raise ValueError(f"Benchmark input {key} must be observed before device transfer.")
                    self.input_digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
                    self.input_digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
                if self.previous_end is not None:
                    self.segments.extend(inputs["cu_seq_lens_q"].diff().tolist())
                return self.training_step(model, inputs, *args, **kwargs)

            self.trainer.training_step = training_step
            return control

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if state.global_step < self.warmup:
                return control
            torch.cuda.synchronize(self.device)
            if state.global_step == self.warmup:
                dist.barrier(device_ids=[self.device])
                torch.cuda.reset_peak_memory_stats(self.device)
                self.previous_end = time.perf_counter()
                return control
            end = time.perf_counter()
            self.steps.append({
                "step": state.global_step,
                "seconds": end - self.previous_end,
                "segments": self.segments,
            })
            self.segments = []
            self.previous_end = end
            if len(self.steps) == self.num_steps:
                self.window_memory = self._peak_memory()
            return control

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self.trainer.training_step = self.training_step
            if len(self.steps) != self.num_steps:
                raise RuntimeError(f"Rank {self.rank} logged an incomplete benchmark window.")
            result = {
                "rank": self.rank,
                "input_sha256": self.input_digest.hexdigest(),
                "initial_memory": self.initial_memory,
                "window_memory": self.window_memory,
                "steps": self.steps,
            }
            self.output.mkdir(parents=True, exist_ok=True)
            with (self.output / f"rank-{self.rank}.json").open("x") as file:
                json.dump(result, file)
                file.write("\n")
            return control

    callbacks_map["torchturbo_cuda_benchmark"] = CudaBenchmark


def summarize(
    directory: Path,
    world_size: int,
    warmup: int,
    num_steps: int,
    utilization: Callable[[list[dict[str, Any]], float], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Reduce synchronized rank timings and effective packed tokens."""
    expected_steps = list(range(warmup + 1, warmup + num_steps + 1))
    reports = []
    for rank in range(world_size):
        report = json.loads((directory / f"rank-{rank}.json").read_text())
        if report["rank"] != rank or [row["step"] for row in report["steps"]] != expected_steps:
            raise ValueError(f"Unexpected rank or step sequence in rank-{rank}.json.")
        memory = report["window_memory"]
        if not 0 < memory["allocated_bytes"] <= memory["reserved_bytes"]:
            raise ValueError(f"Invalid CUDA memory peaks in rank-{rank}.json.")
        reports.append(report)

    durations = []
    tokens = 0
    for rank_steps in zip(*(report["steps"] for report in reports), strict=True):
        for row in rank_steps:
            if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
                raise ValueError(f"Invalid optimizer-step time at step {row['step']}.")
            if not row["segments"] or min(row["segments"]) <= 0:
                raise ValueError(f"Missing or invalid packed segments at step {row['step']}.")
        durations.append(max(row["seconds"] for row in rank_steps))
        tokens += sum(sum(row["segments"]) for row in rank_steps)

    seconds = sum(durations)
    return {
        "warmup_steps": warmup,
        "measured_steps": num_steps,
        "rank_input_sha256": [report.get("input_sha256") for report in reports],
        "median_step_seconds": median(durations),
        "effective_tokens_per_second": tokens / seconds,
        "peak_allocated_bytes": max(report["window_memory"]["allocated_bytes"] for report in reports),
        "peak_reserved_bytes": max(report["window_memory"]["reserved_bytes"] for report in reports),
        "rank_memory": [
            {"rank": report["rank"], "initial": report["initial_memory"], "stable": report["window_memory"]}
            for report in reports
        ],
        **(utilization(reports, seconds) if utilization else {}),
    }


def compare_runs(
    baseline: list[Path],
    candidate: list[Path],
    world_size: int,
    warmup: int,
    num_steps: int,
    utilization: Callable[[list[dict[str, Any]], float], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compare medians after validating input order in every repetition."""
    if len(baseline) < 3 or len(baseline) != len(candidate) or warmup < 20 or num_steps < 50:
        raise ValueError("Use at least three runs per arm, 20 warmup steps and 50 measured steps.")
    if len({path.resolve() for path in baseline + candidate}) != len(baseline) + len(candidate):
        raise ValueError("Each repetition requires a distinct output directory.")

    reference = [summarize(path, world_size, warmup, num_steps, utilization) for path in baseline]
    optimized = [summarize(path, world_size, warmup, num_steps, utilization) for path in candidate]
    expected = reference[0]["rank_input_sha256"]
    if not all(expected) or any(run["rank_input_sha256"] != expected for run in reference + optimized):
        raise ValueError("All repetitions must have matching per-rank input hashes.")

    keys = (
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "effective_tokens_per_second",
        "median_step_seconds",
    )
    if utilization:
        keys += ("estimated_mfu", "estimated_hfu")
    baseline_medians = {key: median(run[key] for run in reference) for key in keys}
    candidate_medians = {key: median(run[key] for run in optimized) for key in keys}
    memory_ratio = candidate_medians["peak_allocated_bytes"] / baseline_medians["peak_allocated_bytes"]
    throughput_ratio = (
        candidate_medians["effective_tokens_per_second"] / baseline_medians["effective_tokens_per_second"]
    )
    result: dict[str, Any] = {
        "repetitions_per_arm": len(baseline),
        "baseline": baseline_medians,
        "candidate": candidate_medians,
        "allocated_reduction_fraction": 1 - memory_ratio,
        "throughput_change_fraction": throughput_ratio - 1,
        "meets_memory_and_throughput_targets": memory_ratio <= 0.90 and throughput_ratio >= 0.95,
    }
    if utilization:
        result["mfu_change_percentage_points"] = 100 * (
            candidate_medians["estimated_mfu"] - baseline_medians["estimated_mfu"]
        )
        result["hfu_change_percentage_points"] = 100 * (
            candidate_medians["estimated_hfu"] - baseline_medians["estimated_hfu"]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--baseline", type=Path, nargs="+")
    parser.add_argument("--candidate", type=Path, nargs="+")
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--engine-config", type=Path)
    parser.add_argument("--peak-bf16-tflops", type=float)
    args = parser.parse_args()
    if min(args.world_size, args.warmup, args.steps) < 1:
        parser.error("world size, warmup and steps must be positive")
    utilization_args = (args.model_config, args.engine_config, args.peak_bf16_tflops)
    utilization = None
    if any(value is not None for value in utilization_args):
        if any(value is None for value in utilization_args):
            parser.error("provide model config, engine config and dense BF16 peak together")
        utilization = make_utilization_estimator(*utilization_args)
    window = (args.world_size, args.warmup, args.steps, utilization)
    if args.directory is not None and args.baseline is None and args.candidate is None:
        result = summarize(args.directory, *window)
    elif args.directory is None and args.baseline and args.candidate:
        result = compare_runs(args.baseline, args.candidate, *window)
    else:
        parser.error("provide a run directory or both --baseline and --candidate")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
else:
    register_swift_callback()
