#!/usr/bin/env python3
"""Opt-in CUDA benchmark & telemetry wrapper around ``scripts/runs/run_swift.py``.

When ``TORCHTURBO_BENCH_JSON`` is set, attaches a lightweight ``TrainerCallback``
that records per-rank CUDA memory peaks (init, steady-state after warmup reset,
and checkpoint save), slowest-rank synchronized step wall times, effective token
throughput, MFU/HFU, and backbone + MoE expert parameter update L2 deltas.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist


def _install_bench_callback(bench_json_path: str, warmup_steps: int) -> None:
    from transformers import TrainerCallback
    from torchturbo.adapters.msswift import trainer as tt_trainer_mod

    orig_train = tt_trainer_mod.TurboTrainerMixin.train

    class _CudaBenchCallback(TrainerCallback):
        def __init__(self) -> None:
            self.warmup_steps = warmup_steps
            self.rank = dist.get_rank() if dist.is_initialized() else 0
            self.world_size = dist.get_world_size() if dist.is_initialized() else 1
            self.init_peak_alloc: int = 0
            self.init_peak_res: int = 0
            self.steady_peak_alloc: int = 0
            self.steady_peak_res: int = 0
            self.ckpt_peak_alloc: int = 0
            self.ckpt_peak_res: int = 0
            self.step_start_t: float | None = None
            self.step_records: list[dict] = []
            self.last_logs: dict = {}
            self.initial_param_snapshots: dict[str, torch.Tensor] = {}
            self.param_deltas: dict[str, dict] = {}
            self.steady_reset_done = False

        @staticmethod
        def _sample_params(model) -> dict[str, torch.Tensor]:
            targets = {}
            want_substrings = (
                "model.layers.0.attention.q_proj.weight",
                "model.layers.3.attention.q_a_proj.weight",
                "model.layers.1.mlp.router.weight",
                "model.layers.1.mlp.experts.fc1_linear.weight",
                "model.layers.1.mlp.experts.fc2_linear.weight",
                "lm_head.weight",
            )
            for name, p in model.named_parameters():
                if any(name.endswith(s) for s in want_substrings):
                    t = p.detach()
                    if hasattr(t, "to_local"):
                        t = t.to_local()
                    targets[name] = t.float().flatten()[:1024].cpu().clone()
            return targets

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                self.init_peak_alloc = torch.cuda.max_memory_allocated()
                self.init_peak_res = torch.cuda.max_memory_reserved()
            if model is not None:
                self.initial_param_snapshots = self._sample_params(model)
            return control

        def on_step_begin(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                if state.global_step == self.warmup_steps and not self.steady_reset_done:
                    torch.cuda.reset_peak_memory_stats()
                    self.steady_reset_done = True
            self.step_start_t = time.perf_counter()
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                self.last_logs = dict(logs)
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - self.step_start_t if self.step_start_t is not None else 0.0
            if dist.is_initialized():
                dt_tensor = torch.tensor([dt], device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float64)
                dist.all_reduce(dt_tensor, op=dist.ReduceOp.MAX)
                dt_max = float(dt_tensor.item())
            else:
                dt_max = dt
            if torch.cuda.is_available() and state.global_step > self.warmup_steps:
                self.steady_peak_alloc = max(self.steady_peak_alloc, torch.cuda.max_memory_allocated())
                self.steady_peak_res = max(self.steady_peak_res, torch.cuda.max_memory_reserved())
            rec = {
                "step": int(state.global_step),
                "step_time_s": round(dt_max, 6),
                "rank_step_time_s": round(dt, 6),
                "cur_alloc_bytes": torch.cuda.memory_allocated() if torch.cuda.is_available() else 0,
                "cur_res_bytes": torch.cuda.memory_reserved() if torch.cuda.is_available() else 0,
            }
            if self.last_logs:
                for k in ("loss", "grad_norm", "learning_rate", "z_loss", "mfu", "hfu"):
                    if k in self.last_logs:
                        rec[k] = self.last_logs[k]
            self.step_records.append(rec)
            return control

        def on_save(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                self.ckpt_peak_alloc = max(self.ckpt_peak_alloc, torch.cuda.max_memory_allocated())
                self.ckpt_peak_res = max(self.ckpt_peak_res, torch.cuda.max_memory_reserved())
            return control

        def on_train_end(self, args, state, control, model=None, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                if not self.steady_reset_done:
                    self.steady_peak_alloc = torch.cuda.max_memory_allocated()
                    self.steady_peak_res = torch.cuda.max_memory_reserved()
            if model is not None and self.initial_param_snapshots:
                after = self._sample_params(model)
                for name, before in self.initial_param_snapshots.items():
                    if name in after:
                        delta = (after[name] - before).norm().item()
                        base = before.norm().item()
                        self.param_deltas[name] = {
                            "l2_delta": delta,
                            "rel_delta": delta / (base + 1e-12),
                            "updated": bool(delta > 0.0),
                        }

            payload = {
                "rank": self.rank,
                "world_size": self.world_size,
                "warmup_steps": self.warmup_steps,
                "total_steps": int(state.global_step),
                "init_peak_alloc_gib": self.init_peak_alloc / (1024**3),
                "init_peak_res_gib": self.init_peak_res / (1024**3),
                "steady_peak_alloc_gib": self.steady_peak_alloc / (1024**3),
                "steady_peak_res_gib": self.steady_peak_res / (1024**3),
                "ckpt_peak_alloc_gib": self.ckpt_peak_alloc / (1024**3),
                "ckpt_peak_res_gib": self.ckpt_peak_res / (1024**3),
                "param_deltas": self.param_deltas,
                "steps": self.step_records,
            }

            if dist.is_initialized():
                gathered = [None for _ in range(self.world_size)]
                dist.all_gather_object(gathered, payload)
            else:
                gathered = [payload]

            if self.rank == 0:
                steady_steps = [r for r in self.step_records if r["step"] > self.warmup_steps]
                step_times = [r["step_time_s"] for r in steady_steps]
                mfus = [r["mfu"] for r in steady_steps if "mfu" in r]
                hfus = [r["hfu"] for r in steady_steps if "hfu" in r]
                seq_len = int(os.environ.get("SEQ_LEN", "2048"))
                mbs = int(os.environ.get("MICRO_BATCH_SIZE", "1"))
                ga = int(os.environ.get("GRAD_ACCUM", "1"))
                sp = int(os.environ.get("SP_SIZE", "1"))
                tokens_per_step = (self.world_size // sp) * mbs * ga * seq_len
                med_step_s = statistics.median(step_times) if step_times else 0.0
                mean_step_s = statistics.mean(step_times) if step_times else 0.0
                summary = {
                    "world_size": self.world_size,
                    "seq_len": seq_len,
                    "micro_batch_size": mbs,
                    "grad_accum": ga,
                    "tokens_per_step": tokens_per_step,
                    "warmup_steps": self.warmup_steps,
                    "steady_step_count": len(steady_steps),
                    "steady_step_time_median_s": med_step_s,
                    "steady_step_time_mean_s": mean_step_s,
                    "effective_tokens_per_s_median": (tokens_per_step / med_step_s) if med_step_s > 0 else 0.0,
                    "mfu_median": statistics.median(mfus) if mfus else None,
                    "hfu_median": statistics.median(hfus) if hfus else None,
                    "max_rank_init_alloc_gib": max(g["init_peak_alloc_gib"] for g in gathered),
                    "max_rank_init_res_gib": max(g["init_peak_res_gib"] for g in gathered),
                    "max_rank_steady_alloc_gib": max(g["steady_peak_alloc_gib"] for g in gathered),
                    "max_rank_steady_res_gib": max(g["steady_peak_res_gib"] for g in gathered),
                    "max_rank_ckpt_alloc_gib": max(g["ckpt_peak_alloc_gib"] for g in gathered),
                    "max_rank_ckpt_res_gib": max(g["ckpt_peak_res_gib"] for g in gathered),
                    "per_rank": [
                        {
                            "rank": g["rank"],
                            "init_peak_alloc_gib": g["init_peak_alloc_gib"],
                            "init_peak_res_gib": g["init_peak_res_gib"],
                            "steady_peak_alloc_gib": g["steady_peak_alloc_gib"],
                            "steady_peak_res_gib": g["steady_peak_res_gib"],
                            "ckpt_peak_alloc_gib": g["ckpt_peak_alloc_gib"],
                            "ckpt_peak_res_gib": g["ckpt_peak_res_gib"],
                            "param_deltas": g["param_deltas"],
                        }
                        for g in gathered
                    ],
                    "steps": self.step_records,
                }
                out_path = Path(bench_json_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(summary, indent=2))
                print(
                    f"[TORCHTURBO_BENCH] saved={out_path} "
                    f"steady_steps={len(steady_steps)} "
                    f"med_step_s={med_step_s:.4f} "
                    f"tok_s={summary['effective_tokens_per_s_median']:.1f} "
                    f"max_steady_alloc_gib={summary['max_rank_steady_alloc_gib']:.2f} "
                    f"max_steady_res_gib={summary['max_rank_steady_res_gib']:.2f}",
                    flush=True,
                )
            return control

    def wrapped_train(self, *args, **kwargs):
        self.add_callback(_CudaBenchCallback())
        return orig_train(self, *args, **kwargs)

    tt_trainer_mod.TurboTrainerMixin.train = wrapped_train


if __name__ == "__main__":
    from swift.cli.utils import try_use_single_device_mode

    try_use_single_device_mode()

    from torchturbo.adapters.msswift.stages import iter_stages, stage_wiring
    from torchturbo.engine.args import parse_torchturbo_args, set_torchturbo_args

    argv = sys.argv[1:]
    stage_names = {spec.name for spec in iter_stages()}
    if argv and argv[0] in stage_names:
        stage, argv = argv[0], argv[1:]
    else:
        stage = "sft"

    tt_args, swift_argv = parse_torchturbo_args(argv)
    set_torchturbo_args(tt_args)
    sys.argv = [sys.argv[0]] + swift_argv

    main = stage_wiring(stage)[1]

    import torchturbo

    torchturbo.activate("msswift")

    bench_json = os.environ.get("TORCHTURBO_BENCH_JSON")
    if bench_json:
        warmup = int(os.environ.get("TORCHTURBO_BENCH_WARMUP", "20"))
        _install_bench_callback(bench_json, warmup)

    main()
