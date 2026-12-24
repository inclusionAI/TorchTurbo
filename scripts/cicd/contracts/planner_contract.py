"""Execution plan contracts emitted by the CI planner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..tools.json_io import JsonDecodeError, content_digest, decode, read_json
from .base import (
    DEVICES,
    SCHEMA_VERSION,
    Contract,
    ContractError,
    Diagnostic,
)
from .base import (
    fail_contract as _fail,
)
from .image_contract import ResolvedImage

JOB_KINDS = ("pytest", "integration")
PLANNER_OUTPUT_STATUSES = ("ready", "failed")


@dataclass(frozen=True)
class VenvSpec(Contract):
    name: str
    requirements: tuple[str, ...]
    overrides: tuple[str, ...]


@dataclass(frozen=True)
class Runtime(Contract):
    device: str
    target: str
    ranks: int
    runner_label: str
    container_options: str
    image: ResolvedImage
    venv: VenvSpec


@dataclass(frozen=True)
class PytestSpec(Contract):
    paths: tuple[str, ...]
    pytest_marker: str = ""


@dataclass(frozen=True)
class IntegrationSpec(Contract):
    suite: str
    case_id: str
    framework: str
    runner_script: str
    runner_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class TestTask(Contract):
    id: str
    spec: PytestSpec | IntegrationSpec


@dataclass(frozen=True)
class Job(Contract):
    id: str
    kind: str
    timeout_minutes: int
    runtime: Runtime
    tasks: tuple[TestTask, ...]


@dataclass(frozen=True)
class ExecutionPlan(Contract):
    plan_id: str
    ci_type: str
    jobs: tuple[Job, ...]


@dataclass(frozen=True)
class PlannerOutput(Contract):
    schema_version: int
    status: str
    errors: tuple[Diagnostic, ...] = ()
    plan: ExecutionPlan | None = None


def plan_digest(plan: ExecutionPlan) -> str:
    """Return the digest that must match ``plan.plan_id``."""
    return content_digest({key: value for key, value in plan.to_dict().items() if key != "plan_id"})


def _validate_plan(plan: ExecutionPlan) -> None:
    expected = plan_digest(plan)
    if plan.plan_id != expected:
        _fail("plan.plan_id", f"does not match contents; expected {expected}")
    job_ids: set[str] = set()
    for index, job in enumerate(plan.jobs):
        if not job.id.strip():
            _fail(f"plan.jobs[{index}].id", "must not be empty")
        if job.id in job_ids:
            _fail(f"plan.jobs[{index}].id", f"duplicates {job.id!r}")
        job_ids.add(job.id)
        if job.kind not in JOB_KINDS:
            _fail(f"plan.jobs[{index}].kind", f"has unknown kind {job.kind!r}")
        if job.timeout_minutes < 1:
            _fail(f"plan.jobs[{index}].timeout_minutes", "must be >= 1")
        if job.runtime.device not in DEVICES:
            _fail(f"plan.jobs[{index}].runtime.device", f"has unknown device {job.runtime.device!r}")
        if job.runtime.image.target != job.runtime.target:
            _fail(f"plan.jobs[{index}].runtime.image.target", "must match runtime target")
        if not job.tasks:
            _fail(f"plan.jobs[{index}].tasks", "must not be empty")
        expected_spec = PytestSpec if job.kind == "pytest" else IntegrationSpec
        task_ids: set[str] = set()
        for task_index, task in enumerate(job.tasks):
            path = f"plan.jobs[{index}].tasks[{task_index}]"
            if not task.id.strip():
                _fail(f"{path}.id", "must not be empty")
            if task.id in task_ids:
                _fail(f"{path}.id", f"duplicates {task.id!r}")
            task_ids.add(task.id)
            if not isinstance(task.spec, expected_spec):
                _fail(f"{path}.spec", f"does not match {job.kind} kind")


def _validate_output(output: PlannerOutput) -> None:
    if output.schema_version != SCHEMA_VERSION:
        _fail("planner_output.schema_version", f"is {output.schema_version}, expected {SCHEMA_VERSION}")
    if output.status not in PLANNER_OUTPUT_STATUSES:
        _fail("planner_output.status", f"has unknown status {output.status!r}")
    if output.status == "ready" and (output.plan is None or output.errors):
        _fail("planner_output", "status=ready requires a plan and no errors")
    if output.status == "failed" and not output.errors:
        _fail("planner_output", "status=failed requires at least one error")
    if output.plan is not None:
        _validate_plan(output.plan)


def load_planner_output(path: Path) -> PlannerOutput:
    """Load and verify a planner output, including failed plans."""
    try:
        output = decode(PlannerOutput, read_json(path), "planner output")
    except (OSError, JsonDecodeError) as exc:
        raise ContractError(f"cannot read planner output {path}: {exc}") from exc
    _validate_output(output)
    return output
