"""Training metric tolerances, TensorBoard extraction, and golden baseline comparison."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MetricTolerance:
    """Error bounds for per-step check: |actual - golden| <= atol + rtol * |golden|."""

    atol: float = 0.0
    rtol: float = 0.0


@dataclass(frozen=True)
class Metrics:
    """Configured training metrics and their per-step comparison tolerances."""

    loss: MetricTolerance | None = None
    grad_norm: MetricTolerance | None = None

    def items(self) -> list[tuple[str, MetricTolerance]]:
        """Return configured (metric_name, tolerance) pairs in deterministic order."""
        return [
            (name, tolerance)
            for name, tolerance in (
                ("loss", self.loss),
                ("grad_norm", self.grad_norm),
            )
            if tolerance is not None
        ]

    def to_dict(self) -> dict[str, dict[str, float]]:
        """Serialize configured tolerances to a JSON-compatible dictionary."""
        return {
            name: {"atol": float(tol.atol), "rtol": float(tol.rtol)}
            for name, tol in self.items()
        }


class MetricsComparer:
    """Extract TensorBoard training curves and compare with or update golden JSON files."""

    def extract_from_tensorboard(
        self,
        event_dir: Path,
        metrics: Metrics,
    ) -> dict[str, dict[int, float]]:
        """Load per-step metric curves from all TensorBoard event files under ``event_dir``."""
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
        from tensorboard.util import tensor_util

        event_files = sorted(event_dir.rglob("events.out.tfevents.*"))
        if not event_files:
            raise ValueError(f"No TensorBoard event files found in {event_dir}")

        collected: dict[str, dict[int, float]] = {
            name: {} for name, _ in metrics.items()
        }
        for event_file in event_files:
            accumulator = EventAccumulator(
                str(event_file),
                size_guidance={"scalars": 0, "tensors": 0},
                purge_orphaned_data=False,
            )
            accumulator.Reload()
            tags = accumulator.Tags()
            scalar_tags = set(tags.get("scalars", ()))
            tensor_tags = set(tags.get("tensors", ()))

            for metric_name, points in collected.items():
                step_entries: list[tuple[int, float]] = []
                # Frameworks log metrics either bare (e.g. "loss") or prefixed ("train/loss").
                for event_tag in (metric_name, f"train/{metric_name}"):
                    if event_tag in scalar_tags:
                        step_entries.extend(
                            (int(event.step), float(event.value))
                            for event in accumulator.Scalars(event_tag)
                        )
                    if event_tag in tensor_tags:
                        for event in accumulator.Tensors(event_tag):
                            array = tensor_util.make_ndarray(event.tensor_proto)
                            if array.size != 1:
                                raise ValueError(
                                    f"{event_tag} step={event.step}: expected scalar tensor"
                                )
                            step_entries.append((int(event.step), float(array.item())))

                for step, value in step_entries:
                    if not math.isfinite(value):
                        raise ValueError(
                            f"Metric {metric_name!r} step={step}: expected finite scalar, got {value!r}"
                        )
                    if step in points and points[step] != value:
                        raise ValueError(
                            f"Conflicting duplicate {metric_name} at step={step}: "
                            f"{points[step]} vs {value}"
                        )
                    points[step] = value

        for metric_name, points in collected.items():
            if not points:
                raise ValueError(f"Metric {metric_name!r} has no recorded steps")
        return collected

    def compare(
        self,
        actual: dict[str, dict[int, float]],
        golden: dict[str, dict[int, float]],
        metrics: Metrics,
    ) -> list[str]:
        """Compare ``actual`` curves against ``golden`` curves within ``metrics`` tolerances.

        Returns:
            List of mismatch descriptions; empty list indicates all checks passed.
        """
        failures: list[str] = []
        for metric_name, tolerance in metrics.items():
            actual_series = actual[metric_name]
            golden_series = golden[metric_name]
            actual_steps = set(actual_series)
            golden_steps = set(golden_series)

            if actual_steps != golden_steps:
                missing = sorted(golden_steps - actual_steps)
                extra = sorted(actual_steps - golden_steps)
                failures.append(
                    f"{metric_name}: missing steps={missing}, unexpected steps={extra}"
                )
                continue

            for step in sorted(actual_steps):
                value = actual_series[step]
                reference = golden_series[step]
                error = abs(value - reference)
                allowed = tolerance.atol + tolerance.rtol * abs(reference)
                if not (error <= allowed):
                    failures.append(
                        f"{metric_name} step={step}: actual={value:.12g}, "
                        f"golden={reference:.12g}, abs_error={error:.12g}, "
                        f"allowed={allowed:.12g}"
                    )
        return failures

    def compare_run(
        self,
        run_dir: Path,
        golden_path: Path,
        metrics: Metrics,
        *,
        update_golden: bool,
        case_snapshot: dict[str, Any],
    ) -> None:
        """Extract run metrics, save ``actual.json``, and compare with or update ``golden_path``."""
        from tests.integration_tests.metrics_report import write_metrics_report

        actual = self.extract_from_tensorboard(run_dir / "tensorboard", metrics)
        serialized_metrics = {
            name: {str(step): actual[name][step] for step in sorted(actual[name])}
            for name, _ in metrics.items()
        }
        payload = {"metrics": serialized_metrics, "case": case_snapshot}
        serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        (run_dir / "actual.json").write_text(serialized, encoding="utf-8")

        if update_golden:
            self._update_golden(golden_path, serialized)
            return

        golden_raw = json.loads(golden_path.read_text(encoding="utf-8"))["metrics"]
        golden = {
            name: {int(step): float(val) for step, val in series.items()}
            for name, series in golden_raw.items()
        }
        failures = self.compare(actual, golden, metrics)
        write_metrics_report(
            actual,
            golden,
            metrics,
            run_dir=run_dir,
            golden_path=golden_path,
            failures=failures,
        )
        if failures:
            raise ValueError("Regression failed:\n" + "\n".join(failures))

        first_series = next(iter(actual.values()))
        print(
            f"Regression passed: {len(actual)} metrics x {len(first_series)} steps",
            flush=True,
        )

    def _update_golden(self, golden_path: Path, serialized: str) -> None:
        """Atomically replace ``golden_path`` via an fsynced sibling temporary file."""
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=golden_path.parent,
            prefix=".golden-",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            try:
                stream.write(serialized)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temp_path.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp_path, golden_path)
        finally:
            temp_path.unlink(missing_ok=True)

        print(
            f"Golden updated: {golden_path} (baseline update, not a regression check)",
            flush=True,
        )
