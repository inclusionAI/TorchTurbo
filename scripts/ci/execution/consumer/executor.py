#!/usr/bin/env python3
"""Execute one planned CI job and write a self-contained JobResult."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from ...contracts.base import SCHEMA_VERSION, ContractError
from ...contracts.executor_contract import (
    JOB_RESULT_FILENAME,
    Failure,
    JobResult,
    TaskResult,
)
from ...contracts.planner_contract import (
    ExecutionPlan,
    Job,
    PytestSpec,
    TestTask,
    load_planner_output,
)
from ...tools.json_io import canonical_json, write_json
from ...tools.repository import repository_root
from . import job_support
from .process import run_stream, timeout_budget
from .runtime.device_probe import probe_command
from .runtime.venv_manager import Venv, VenvManager


class ExecutorError(ValueError):
    """Raised when a requested job cannot be executed."""


PROBE_TIMEOUT_SECONDS = 300


def _job_result(
    plan: ExecutionPlan,
    job: Job,
    *,
    status: str,
    duration_seconds: int,
    tasks: tuple[TaskResult, ...] = (),
    failure: Failure | None = None,
    artifact_paths: dict[str, str] | None = None,
) -> JobResult:
    return JobResult(
        SCHEMA_VERSION,
        plan.plan_id,
        job.id,
        job.kind,
        status,
        duration_seconds,
        job.runtime,
        tasks,
        failure,
        artifact_paths or {},
    )


def _load_ready_plan(path: Path) -> ExecutionPlan:
    try:
        output = load_planner_output(path)
    except ContractError as exc:
        raise ExecutorError(str(exc)) from exc
    if output.status != "ready" or output.plan is None:
        details = "; ".join(issue.message for issue in output.errors)
        raise ExecutorError(f"planner output is not ready: {details}")
    return output.plan


def _job(plan: ExecutionPlan, job_id: str) -> Job:
    job = next((item for item in plan.jobs if item.id == job_id), None)
    if job is None:
        raise ExecutorError(f"job {job_id!r} is not in plan {plan.plan_id}")
    return job


def _probe_environment(
    venv: Venv,
    job: Job,
    *,
    root: Path,
    log_path: Path,
    timeout_seconds: int,
) -> tuple[int, bool]:
    return run_stream(
        probe_command(venv.python, job.runtime.device),
        cwd=root,
        environment=venv.environment(),
        log_path=log_path,
        timeout_seconds=timeout_seconds,
    )


def _prepare_environment(
    job: Job,
    *,
    root: Path,
    venv_root: Path,
    log_path: Path,
    deadline: float,
) -> tuple[Venv | None, str, Failure | None]:
    try:
        venv = VenvManager(root, venv_root, job.runtime.device, log_path, job.runtime.venv).ensure()
        limit, limited = timeout_budget(deadline, PROBE_TIMEOUT_SECONDS)
        timeout = Failure("job-timeout", f"job budget exhausted after {job.timeout_minutes} minutes")
        if limit == 0:
            return venv, "failed", timeout
        rc, timed_out = _probe_environment(venv, job, root=root, log_path=log_path, timeout_seconds=limit)
        if rc == 0:
            return venv, "passed", None
        if timed_out and limited:
            return venv, "failed", timeout
        return (
            venv,
            "infra_error",
            Failure(
                "environment-probe-timeout" if timed_out else "environment-probe",
                f"environment probe failed with rc={rc}",
            ),
        )
    except Exception as exc:  # noqa: BLE001 - every setup failure must produce a result
        return None, "infra_error", Failure("environment-setup", f"{type(exc).__name__}: {exc}")


def _task_command(
    venv: Venv,
    job: Job,
    task: TestTask,
    *,
    index: int,
    root: Path,
    output_dir: Path,
) -> tuple[list[str], dict[str, str], Path | None]:
    if isinstance(task.spec, PytestSpec):
        junit = output_dir / "junit" / f"task-{index:02d}.xml"
        junit.parent.mkdir(parents=True, exist_ok=True)
        return job_support.pytest_command(venv, task.spec, junit), venv.environment(), junit
    return (
        job_support.integration_command(venv, task.spec, job, root=root, output_dir=output_dir),
        job_support.integration_environment(venv, root),
        None,
    )


def _execute_tasks(
    venv: Venv,
    job: Job,
    *,
    root: Path,
    output_dir: Path,
    log_path: Path,
    deadline: float,
) -> tuple[str, list[TaskResult], list[Path]]:
    results: list[TaskResult] = []
    junit_paths: list[Path] = []
    for index, task in enumerate(job.tasks):
        limit = max(0, int(deadline - time.monotonic()))
        timeout = Failure("job-timeout", f"job budget exhausted after {job.timeout_minutes} minutes")
        if limit == 0:
            results.append(TaskResult(task.id, "failed", 124, failure=timeout))
            return "failed", results, junit_paths
        started, junit = time.monotonic(), None
        try:
            command, environment, junit = _task_command(venv, job, task, index=index, root=root, output_dir=output_dir)
            if junit is not None:
                junit_paths.append(junit)
            exit_code, timed_out = run_stream(
                command,
                cwd=root,
                environment=environment,
                log_path=log_path,
                timeout_seconds=limit,
            )
            if exit_code:
                status = "failed"
                failure = timeout if timed_out else Failure("task-failed", f"task exited with code {exit_code}")
            else:
                status, failure = "passed", None
        except KeyboardInterrupt:
            status, exit_code = "cancelled", 130
            failure = Failure("cancelled", "cancelled")
        except Exception as exc:  # noqa: BLE001 - report task infrastructure failure
            status, exit_code = "infra_error", 2
            failure = Failure("task-setup", f"{type(exc).__name__}: {exc}")
        evidence = job_support.pytest_evidence(junit) if junit is not None and junit.is_file() else None
        results.append(TaskResult(task.id, status, exit_code, evidence, failure))
        if status != "passed":
            elapsed = int(time.monotonic() - started)
            print(f"task {task.id} finished in {elapsed}s with status={status}", flush=True)
            return status, results, junit_paths
    return "passed", results, junit_paths


def execute_job(
    plan: ExecutionPlan,
    job_id: str,
    *,
    output_dir: Path,
    root: Path | None = None,
) -> JobResult:
    """Execute one Job from a ready ExecutionPlan."""
    job, root = _job(plan, job_id), root or repository_root()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path, merged_junit = output_dir / "turbo-ci.log", output_dir / "pytest.xml"
    venv_root = Path(os.environ.get("CI_VENV_ROOT", Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "turbo-ci-venv"))
    log_path.write_text("", encoding="utf-8")
    started = time.monotonic()
    deadline = started + job.timeout_minutes * 60
    provisional = _job_result(
        plan,
        job,
        status="infra_error",
        duration_seconds=0,
        failure=Failure("executor-incomplete", "executor did not finalize JobResult"),
        artifact_paths={"log": log_path.name},
    )
    write_json(output_dir / JOB_RESULT_FILENAME, provisional.to_dict())

    venv, status, failure = _prepare_environment(
        job,
        root=root,
        venv_root=venv_root,
        log_path=log_path,
        deadline=deadline,
    )
    task_results: list[TaskResult] = []
    junit_paths: list[Path] = []
    if status == "passed" and venv is not None:
        status, task_results, junit_paths = _execute_tasks(
            venv,
            job,
            root=root,
            output_dir=output_dir,
            log_path=log_path,
            deadline=deadline,
        )
    job_support.prune_integration_artifacts(output_dir)
    job_support.merge_junit_reports(junit_paths, merged_junit)

    artifacts = {"log": log_path.name}
    if job.kind == "pytest":
        artifacts["junit"] = merged_junit.name
    if job.kind == "integration" and (output_dir / "integration").is_dir():
        artifacts["integration"] = "integration"
    result = _job_result(
        plan,
        job,
        status=status,
        duration_seconds=int(time.monotonic() - started),
        tasks=tuple(task_results),
        failure=failure,
        artifact_paths=artifacts,
    )
    write_json(output_dir / JOB_RESULT_FILENAME, result.to_dict())
    return result


def render_summary(result: JobResult) -> str:
    lines = [
        f"## CI Job: {result.status}",
        "",
        f"- job: `{result.job_id}`",
        f"- plan: `{result.plan_id}`",
        f"- duration: {result.duration_seconds}s",
    ]
    evidence = [task.evidence for task in result.tasks if task.evidence is not None]
    if result.kind == "pytest" and evidence:
        totals = [
            sum(getattr(item, name) for item in evidence)
            for name in ("tests_total", "tests_failed", "tests_errors", "tests_skipped")
        ]
        lines.append(f"- pytest: {totals[0]} tests, {totals[1]} failed, {totals[2]} errors, {totals[3]} skipped")
    elif result.kind == "integration" and "integration" in result.artifact_paths:
        lines.append(f"- integration: {result.artifact_paths['integration']}")
    failure = result.failure or next((task.failure for task in result.tasks if task.failure is not None), None)
    if failure is not None:
        lines.append(f"- failure: `{failure.code}`: {failure.message}")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--root", default=None)
    parser.add_argument("--summary", default="")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else repository_root()
    try:
        plan = _load_ready_plan(Path(args.plan))
        default_output = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "ci-job"
        output_dir = Path(args.output).resolve().parent if args.output else default_output
        result = execute_job(plan, args.job_id, output_dir=output_dir, root=root)
    except (ContractError, ExecutorError, OSError) as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 2
    if args.output:
        write_json(Path(args.output), result.to_dict())
    else:
        print(canonical_json(result.to_dict()))
    if args.summary:
        with Path(args.summary).open("a", encoding="utf-8") as output:
            output.write(render_summary(result))
    return 0 if result.status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
