"""Render integration metric comparisons as Markdown reports."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from tests.integration_tests.metrics_comparer import Metrics

METRICS_REPORT_FILENAME = "metrics-report.md"


def error_percent(actual: float, reference: float) -> float | None:
    """Return relative error as a percentage, or None when the baseline is zero."""
    if reference == 0:
        return None
    return abs(actual - reference) / abs(reference) * 100.0


def _format_percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.6g}%"


def _case_name(run_dir: Path, golden_path: Path) -> str:
    cases_root = Path(__file__).resolve().parent / "cases"
    try:
        relative = golden_path.parent.relative_to(cases_root)
    except ValueError:
        return run_dir.parent.name
    return relative.as_posix() if relative != Path(".") else run_dir.parent.name


def write_metrics_report(
    actual: dict[str, dict[int, float]],
    golden: dict[str, dict[int, float]],
    metrics: Metrics,
    *,
    run_dir: Path,
    golden_path: Path,
    failures: Sequence[str] = (),
) -> None:
    """Write per-step comparisons to ``metrics-report.md`` and print them to the log."""
    metric_sections: list[list[str]] = []
    max_error: tuple[float, str, int] | None = None
    passed_points = 0
    total_points = 0

    for metric_name, tolerance in metrics.items():
        atol, rtol = float(tolerance.atol), float(tolerance.rtol)
        actual_points = actual.get(metric_name, {})
        golden_points = golden.get(metric_name, {})
        steps = sorted(actual_points.keys() | golden_points.keys())
        total_points += len(steps)
        lines_for_metric = [
            f"### {metric_name}",
            "",
            f"Threshold: `atol={atol:.12g}`, `rtol={rtol:.12g}`",
            "",
            "| Step | Actual | Golden | Error (%) | Result |",
            "| ---: | ---: | ---: | ---: | :---: |",
        ]

        for step in steps:
            value = actual_points.get(step)
            reference = golden_points.get(step)
            if value is None:
                assert reference is not None
                lines_for_metric.append(
                    f"| {step} | - | {reference:.12g} | N/A | MISSING |"
                )
                continue
            if reference is None:
                lines_for_metric.append(
                    f"| {step} | {value:.12g} | - | N/A | EXTRA |"
                )
                continue

            percent = error_percent(value, reference)
            passed = abs(value - reference) <= atol + rtol * abs(reference)
            if passed:
                passed_points += 1
            if percent is not None and (
                max_error is None or percent > max_error[0]
            ):
                max_error = (percent, metric_name, step)
            lines_for_metric.append(
                f"| {step} | {value:.12g} | {reference:.12g} | "
                f"{_format_percent(percent)} | {'PASS' if passed else 'FAIL'} |"
            )
        metric_sections.append(lines_for_metric)

    lines = [
        f"## Integration Metrics: {_case_name(run_dir, golden_path)}",
        "",
        f"- Result: **{'PASS' if not failures else 'FAIL'}** "
        f"({passed_points}/{total_points})",
        f"- Golden: `{golden_path.name}`",
        "- Error (%): `abs(actual - golden) / abs(golden) * 100`",
        "- Tolerance: `abs(actual - golden) <= atol + rtol * abs(golden)`",
    ]
    if max_error is None:
        lines.append("- Max error: N/A")
    else:
        lines.append(
            f"- Max error: {_format_percent(max_error[0])} "
            f"({max_error[1]}, step {max_error[2]})"
        )

    for section in metric_sections:
        lines += ["", *section]
    report = "\n".join(lines) + "\n"
    (run_dir / METRICS_REPORT_FILENAME).write_text(report, encoding="utf-8")
    print(report, end="", flush=True)
