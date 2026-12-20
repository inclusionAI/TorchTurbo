"""Compile CI configuration into an execution plan."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

from ...contracts.base import PROFILE_NAMES, Diagnostic, DiagnosticError
from ...contracts.image_contract import ResolvedImage
from ...contracts.planner_contract import (
    ExecutionPlan,
    IntegrationSpec,
    Job,
    PytestSpec,
    Runtime,
    TestTask,
    VenvSpec,
    plan_digest,
)
from ...image.build_image import resolve_image
from ...image.image_config import RuntimeImage
from ...image.registry import RegistryError
from .config import FRAMEWORK_VENVS, CiConfig, IntegrationCaseConfig, PytestJobConfig

_DIGEST_REF = re.compile(r"[^@]+@sha256:[0-9a-f]{64}\Z")


def _issue(path: str, message: str, code: str = "invalid-plan") -> Diagnostic:
    return Diagnostic(code=code, location=path, message=message)


@dataclass(frozen=True)
class PlanOptions:
    ci_type: str
    image_filter: str = ""
    image_exclude: str = ""
    target_filter: str = ""
    image_bindings: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ci_type not in PROFILE_NAMES:
            message = f"unknown ci_type {self.ci_type!r}"
            raise DiagnosticError((_issue("plan.ci_type", message, "invalid-ci-type"),))


@dataclass(frozen=True)
class _Selection:
    image: RuntimeImage
    pytest: tuple[PytestJobConfig, ...]
    integration: tuple[IntegrationCaseConfig, ...]


@dataclass(frozen=True)
class _JobPlan:
    id: str
    kind: str
    timeout_minutes: int
    ranks: int
    runner_label: str
    image: RuntimeImage
    venv_name: str
    task: TestTask


def slugify(value: str) -> str:
    """Return a lowercase identifier safe for Job IDs."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "job"


def _resolve_venv_name(
    config: CiConfig,
    model_type: str | None,
    framework: str | None,
) -> str:
    framework = FRAMEWORK_VENVS.get(framework, framework) if framework else None
    names = (
        f"{model_type}_{framework}" if model_type and framework else "",
        framework,
        model_type,
        "default",
    )
    return next((name for name in names if name in config.venvs), "default")


def _select_profile(
    config: CiConfig,
    options: PlanOptions,
) -> tuple[tuple[_Selection, ...], tuple[Diagnostic, ...]]:
    profile_name = options.ci_type
    if options.image_filter and options.image_filter not in config.runtime_images:
        return (), (
            _issue(
                "image_filter",
                f"unknown image {options.image_filter!r}",
                "unknown-image",
            ),
        )
    excluded_images = set(options.image_exclude.replace(",", " ").split())
    unknown_excluded = sorted(excluded_images - set(config.runtime_images))
    if unknown_excluded:
        return (), tuple(
            _issue(
                "image_exclude",
                f"unknown image {image_id!r}",
                "unknown-image",
            )
            for image_id in unknown_excluded
        )
    targets = set(options.target_filter.replace(",", " ").split())
    selections: list[_Selection] = []
    issues: list[Diagnostic] = []
    matched_targets: set[str] = set()
    integration_definitions = config.tests.integration.cases
    for index, entry in enumerate(config.profiles[profile_name]):
        if options.image_filter and entry.image != options.image_filter:
            continue
        image = config.runtime_images[entry.image]
        if image.image_id in excluded_images:
            continue
        if targets and image.target not in targets:
            continue
        where = f"profiles.{profile_name}[{index}]"
        matched_targets.add(image.target)
        pytest_dirs = tuple(entry.pytest_dirs or ())
        integration_cases = tuple(entry.integration_cases or ())
        device = config.platforms[image.target].device
        pytest_selections: list[PytestJobConfig] = []
        if "all" in pytest_dirs:
            pytest_groups = config.tests.pytest.dirs.values()
        else:
            pytest_groups = (config.tests.pytest.dirs[name] for name in pytest_dirs)
        for jobs in pytest_groups:
            pytest_selections.extend(jobs)
        selected_cases = tuple(
            case for case in integration_definitions if "all" in integration_cases or case.selector in integration_cases
        )
        integration_selections = tuple(case for case in selected_cases if case.device == device)
        issues.extend(
            _issue(
                f"{where}.integration_cases.{case.selector}",
                f"case device {case.device!r} does not match {device!r}",
                "integration-device-mismatch",
            )
            for case in selected_cases
            if case.device != device and "all" not in integration_cases
        )
        selection = _Selection(
            image,
            tuple(pytest_selections),
            integration_selections,
        )
        if pytest_selections or integration_selections:
            selections.append(selection)
    unknown = sorted(targets - matched_targets)
    if unknown:
        issues.extend(
            _issue(
                target,
                f"target {target!r} is not selected by profile {profile_name!r}",
                "unknown-target",
            )
            for target in unknown
        )
    if options.image_filter and not matched_targets:
        issues.append(
            _issue(
                "image_filter",
                f"profile {profile_name!r} does not select {options.image_filter!r}",
                "unused-image-filter",
            )
        )
    return tuple(selections), tuple(issues)


def _resolve_plan_images(
    config: CiConfig,
    options: PlanOptions,
    required_image_ids: Iterable[str],
) -> tuple[dict[str, ResolvedImage], tuple[Diagnostic, ...]]:
    images: dict[str, ResolvedImage] = {}
    issues: list[Diagnostic] = []
    for image_id in sorted(set(required_image_ids)):
        image = config.runtime_images[image_id]
        where = f"runtime_images.{image_id}.ref"
        binding = options.image_bindings.get(image_id)
        ref = image.ref if binding is None else binding
        if image.kind == "container" and not _DIGEST_REF.fullmatch(ref):
            if binding is not None:
                issues.append(
                    _issue(
                        where,
                        "must be repository@sha256:<64 lowercase hex>",
                        "invalid-image",
                    )
                )
                continue
            spec = config.image_specs[image_id]
            try:
                ref = resolve_image(spec).ref
            except RegistryError as exc:
                issues.append(_issue(where, str(exc), "image-resolution"))
                continue
        images[image_id] = ResolvedImage(
            image.image_id,
            image.target,
            image.kind,
            ref,
        )
    return (images, ()) if not issues else ({}, tuple(issues))


def _claim_job_id(base: str, seen: set[str], suffix: str) -> str:
    candidate = base
    index = 1
    while candidate in seen:
        tail = f"-{index}" if index > 1 else ""
        candidate = slugify(f"{base}-{suffix}{tail}")
        index += 1
    seen.add(candidate)
    return candidate


def _job_plan(
    config: CiConfig,
    job_ids: set[str],
    issues: list[Diagnostic],
    *,
    base: str,
    kind: str,
    image: RuntimeImage,
    ranks: int,
    venv_name: str,
    task: PytestSpec | IntegrationSpec,
    timeout: int | None,
) -> _JobPlan | None:
    target = image.target
    platform = config.platforms[target]
    device = platform.device
    runner = platform.runner
    capacities = sorted(capacity for capacity in runner.capacities if capacity >= ranks)
    if not capacities:
        issues.append(
            _issue(
                f"platforms.{target}.runner.capacities",
                f"no runner capacity >= {ranks}",
                "missing-runner",
            )
        )
        return None
    if timeout is None:
        timeout_path = (
            "tests.pytest.timeout_minutes" if kind == "pytest" else f"tests.integration.timeout_minutes.{device}"
        )
        issues.append(
            _issue(
                timeout_path,
                f"missing {kind} timeout",
                "missing-timeout",
            )
        )
        return None
    capacity = capacities[0]
    runner_label = runner.label or f"{runner.label_prefix}-{capacity}"
    job_id = _claim_job_id(slugify(base), job_ids, f"{target}/{capacity}")
    return _JobPlan(
        id=job_id,
        kind=kind,
        timeout_minutes=timeout,
        ranks=ranks,
        runner_label=runner_label,
        image=image,
        venv_name=venv_name,
        task=TestTask(f"{job_id}/run", task),
    )


def _materialize_job(
    config: CiConfig,
    plan: _JobPlan,
    image: ResolvedImage,
) -> Job:
    venv = config.venvs[plan.venv_name]
    target = plan.image.target
    runtime = Runtime(
        config.platforms[target].device,
        target,
        plan.ranks,
        plan.runner_label,
        "--user root",
        image,
        VenvSpec(plan.venv_name, tuple(venv.requirements), tuple(venv.overrides)),
    )
    return Job(plan.id, plan.kind, plan.timeout_minutes, runtime, (plan.task,))


def _pytest_job_plans(
    config: CiConfig,
    selections: tuple[_Selection, ...],
    ci_type: str,
) -> tuple[tuple[_JobPlan, ...], tuple[Diagnostic, ...]]:
    issues: list[Diagnostic] = []
    job_ids: set[str] = set()
    plans: list[_JobPlan] = []
    pytest_marker = "not slow" if ci_type == "pull_request" else ""
    for selection in selections:
        for definition in selection.pytest:
            plan = _job_plan(
                config,
                job_ids,
                issues,
                base=definition.id,
                kind="pytest",
                image=selection.image,
                ranks=definition.ranks,
                venv_name=definition.venv,
                task=PytestSpec(tuple(definition.paths), pytest_marker),
                timeout=config.tests.pytest.timeout_minutes,
            )
            if plan is not None:
                plans.append(plan)
    return tuple(plans), tuple(issues)


def _integration_job_plans(
    config: CiConfig,
    selections: tuple[_Selection, ...],
    ci_type: str,
) -> tuple[tuple[_JobPlan, ...], tuple[Diagnostic, ...]]:
    issues: list[Diagnostic] = []
    job_ids: set[str] = set()
    plans: list[_JobPlan] = []

    runner_args = ("--no-save-checkpoint",) if ci_type == "pull_request" else ()
    for selection in selections:
        image = selection.image
        for case in selection.integration:
            plan = _job_plan(
                config,
                job_ids,
                issues,
                base=f"integration-{case.suite}-{case.case_id}",
                kind="integration",
                image=image,
                ranks=case.ranks,
                venv_name=_resolve_venv_name(
                    config,
                    case.model_type,
                    case.framework,
                ),
                task=IntegrationSpec(
                    case.suite,
                    case.case_id,
                    case.framework,
                    "tests/integration_tests/run_test.py",
                    runner_args=runner_args,
                ),
                timeout=config.tests.integration.timeout_minutes.get(case.device),
            )
            if plan is not None:
                plans.append(plan)
    return tuple(plans), tuple(issues)


def _build_jobs(
    config: CiConfig,
    options: PlanOptions,
) -> tuple[tuple[Job, ...], tuple[Diagnostic, ...]]:
    selections, issues = _select_profile(config, options)
    if issues:
        return (), issues

    pytest_plans, pytest_issues = _pytest_job_plans(config, selections, options.ci_type)
    integration_plans, integration_issues = _integration_job_plans(
        config,
        selections,
        options.ci_type,
    )
    issues = (*pytest_issues, *integration_issues)
    if issues:
        return (), issues

    plans = sorted((*pytest_plans, *integration_plans), key=lambda plan: plan.id)
    images, issues = _resolve_plan_images(
        config,
        options,
        {plan.image.image_id for plan in plans},
    )
    if issues:
        return (), issues

    jobs = tuple(_materialize_job(config, plan, images[plan.image.image_id]) for plan in plans)
    return jobs, ()


def build_plan(
    config: CiConfig,
    options: PlanOptions,
) -> ExecutionPlan:
    jobs, issues = _build_jobs(config, options)
    if issues:
        raise DiagnosticError(issues)
    plan = ExecutionPlan(plan_id="", ci_type=options.ci_type, jobs=jobs)
    return replace(plan, plan_id=plan_digest(plan))
