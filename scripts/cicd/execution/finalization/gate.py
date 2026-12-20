#!/usr/bin/env python3
"""Finalize an ExecutionPlan against JobResults and write a GateDecision."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...contracts.base import SCHEMA_VERSION, Contract, ContractError
from ...contracts.executor_contract import (
    JOB_RESULT_FILENAME,
    JobResult,
    load_job_result,
)
from ...contracts.planner_contract import (
    ExecutionPlan,
    Job,
    PlannerOutput,
    PytestSpec,
    load_planner_output,
)
from ...tools.json_io import canonical_json, write_json

FAILED_STATUSES = ("failed", "infra_error", "cancelled")
METRICS_REPORT_FILENAME = "metrics-report.md"


@dataclass(frozen=True)
class GateDecision(Contract):
    schema_version: int
    plan_id: str
    status: str
    summary: dict[str, int]
    failures: tuple[dict[str, Any], ...]


def _failure(
    code: str, detail: str, *, job_id: str = "", task_id: str = "", path: str = ""
) -> dict[str, Any]:
    fields = {"job_id": job_id, "task_id": task_id, "path": path}
    return {"code": code, "detail": detail, **{key: value for key, value in fields.items() if value}}


def _plan_failures(plan: ExecutionPlan) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    routes: set[tuple[str, str, str, str, str]] = set()
    for job in plan.jobs:
        for task in job.tasks:
            if not isinstance(task.spec, PytestSpec):
                continue
            for path in task.spec.paths:
                route = (
                    job.runtime.image.image_id,
                    path,
                    job.runtime.target,
                    job.runtime.device,
                    job.runtime.venv.name,
                )
                if route in routes:
                    failures.append(_failure(
                        "duplicate-route", f"duplicate route {route}",
                        job_id=job.id, task_id=task.id,
                    ))
                routes.add(route)
    return failures


def _job_failures(plan: ExecutionPlan, job: Job, result: JobResult) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []

    def add(code: str, detail: str, task_id: str = "") -> None:
        failures.append(_failure(code, detail, job_id=job.id, task_id=task_id))

    if result.plan_id != plan.plan_id:
        add("result-plan-id", "result plan_id differs from Plan")
    if result.kind != job.kind:
        add("result-kind", "result kind differs from Plan")
    if result.runtime.to_dict() != job.runtime.to_dict():
        add("result-runtime", "result runtime differs from Plan")

    expected = {task.id for task in job.tasks}
    actual = {task.id: task for task in result.tasks}
    for task_id, count in Counter(task.id for task in result.tasks).items():
        if count > 1:
            add("duplicate-task-result", "duplicate task result", task_id)
        elif task_id not in expected:
            add("unknown-task-result", "task result is not in plan", task_id)

    if result.status == "passed":
        if set(actual) != expected:
            add("result-tasks", "passed result does not cover all planned tasks")
        if any(task.status != "passed" or task.exit_code != 0 for task in actual.values()):
            add("result-task-status", "passed job has a non-passing task")
        if job.kind == "pytest":
            for task_id, task in actual.items():
                evidence = task.evidence
                if evidence is None:
                    add("pytest-no-evidence", "pytest task has no execution evidence", task_id)
                    continue
                if evidence.tests_total == 0:
                    add("pytest-no-tests", "pytest collected no tests", task_id)
                elif evidence.tests_skipped == evidence.tests_total:
                    add("pytest-all-skipped", "pytest skipped all collected tests", task_id)
                if evidence.tests_failed or evidence.tests_errors:
                    add("pytest-failures", "pytest evidence contains failures or errors", task_id)
        elif not result.artifact_paths.get("integration"):
            add("integration-artifact", "integration result has no artifact directory")
    elif result.status == "failed" and result.failure is None and not any(
        task.status == "failed" and task.failure is not None for task in result.tasks
    ):
        add("failed-detail", "failed result has no failure evidence")
    return failures


def _decision(plan_id: str, failures: list[dict[str, Any]], summary: dict[str, int]) -> GateDecision:
    return GateDecision(
        SCHEMA_VERSION, plan_id, "passed" if not failures else "failed",
        summary, tuple(failures),
    )


def decide_plan(plan: ExecutionPlan, results: list[JobResult]) -> GateDecision:
    """Judge one ExecutionPlan and its JobResults."""
    failures = _plan_failures(plan)
    by_id: dict[str, list[JobResult]] = {}
    for result in results:
        by_id.setdefault(result.job_id, []).append(result)
    expected = {job.id: job for job in plan.jobs}
    for job_id, values in sorted(by_id.items()):
        if len(values) > 1:
            failures.append(_failure("duplicate-result", "multiple results for one job", job_id=job_id))
        if job_id not in expected:
            failures.append(_failure("unexpected-result", "result job is not in Plan", job_id=job_id))
        elif len(values) == 1:
            result = values[0]
            failures.extend(_job_failures(plan, expected[job_id], result))
            if result.status in FAILED_STATUSES:
                failures.append(_failure(
                    f"job-{result.status}",
                    f"job finished with status {result.status}",
                    job_id=job_id,
                ))
    missing = sorted(set(expected) - set(by_id))
    failures.extend(
        _failure("missing-result", "planned job has no result", job_id=job_id) for job_id in missing
    )
    counts = Counter(
        values[0].status for job_id, values in by_id.items()
        if job_id in expected and len(values) == 1
    )
    summary = {
        "expected_jobs": len(plan.jobs),
        "reported_jobs": len(results),
        "passed": counts["passed"],
        "failed": sum(counts[status] for status in FAILED_STATUSES),
        "missing": len(missing),
        "unexpected": sum(job_id not in expected for job_id in by_id),
    }
    return _decision(plan.plan_id, failures, summary)


def decide_planner_output(output: PlannerOutput) -> GateDecision:
    """Turn a failed PlannerOutput into a failed GateDecision."""
    failures = [
        _failure(f"planner-output-{issue.code}", issue.message, path=issue.location)
        for issue in output.errors
    ] or [_failure(
        "planner-output-not-ready", f"planner output status is {output.status!r}, not 'ready'"
    )]
    summary = dict.fromkeys(
        ("expected_jobs", "reported_jobs", "passed", "failed", "missing", "unexpected"), 0
    )
    return _decision(output.plan.plan_id if output.plan else "", failures, summary)


def _load_results(path: Path | None) -> list[JobResult]:
    if path is None:
        return []
    if path.is_file():
        return [load_job_result(path)]
    if path.is_dir():
        return [load_job_result(item) for item in sorted(path.rglob(JOB_RESULT_FILENAME))]
    raise ContractError(f"results path does not exist: {path}")


def _load_metrics_reports(path: Path | None) -> list[str]:
    if path is None:
        return []
    if path.is_file():
        report = (
            path
            if path.name == METRICS_REPORT_FILENAME
            else path.with_name(METRICS_REPORT_FILENAME)
        )
        return [report.read_text(encoding="utf-8")] if report.is_file() else []
    if path.is_dir():
        return [
            report.read_text(encoding="utf-8")
            for report in sorted(path.rglob(METRICS_REPORT_FILENAME))
        ]
    raise ContractError(f"results path does not exist: {path}")


def render_summary(
    decision: GateDecision, metrics_reports: Sequence[str] = ()
) -> str:
    summary = decision.summary
    lines = [
        f"## CI Gate: {decision.status}", "",
        "| expected | reported | passed | failed | missing | unexpected |",
        "|---:|---:|---:|---:|---:|---:|",
        "| {expected_jobs} | {reported_jobs} | {passed} | {failed} | "
        "{missing} | {unexpected} |".format(**summary),
    ]
    if decision.failures:
        lines += ["", "### Failures", ""]
        for failure in decision.failures:
            target = failure.get("job_id") or failure.get("task_id") or failure.get("path") or ""
            prefix = f"`{target}`: " if target else ""
            lines.append(f"- `{failure['code']}`: {prefix}{failure['detail']}")
    for report in metrics_reports:
        lines += ["", "---", "", report.rstrip()]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--results", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--summary", default="")
    args = parser.parse_args(argv)
    metrics_reports: list[str] = []
    try:
        output = load_planner_output(Path(args.plan))
        if output.status == "ready":
            assert output.plan is not None
            results_path = Path(args.results) if args.results else None
            decision = decide_plan(output.plan, _load_results(results_path))
            metrics_reports = _load_metrics_reports(results_path)
        else:
            decision = decide_planner_output(output)
    except (ContractError, OSError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 2
    if args.output:
        write_json(Path(args.output), decision.to_dict())
    else:
        print(canonical_json(decision.to_dict()))
    if args.summary:
        with Path(args.summary).open("a", encoding="utf-8") as summary:
            summary.write(render_summary(decision, metrics_reports))
    return 0 if decision.status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
