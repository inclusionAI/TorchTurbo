#!/usr/bin/env python3
"""Compile CI configuration and test facts into an execution plan."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from ...contracts.base import (
    PROFILE_NAMES,
    ContractError,
    Diagnostic,
    DiagnosticError,
    GitSource,
    SCHEMA_VERSION,
)
from ...contracts.image_contract import ResolvedImage
from ...contracts.planner_contract import (
    CHANGE_MODES,
    ExecutionPlan,
    IntegrationSpec,
    Job,
    PlannerOutput,
    PytestSpec,
    Runtime,
    TestTask,
    VenvSpec,
    plan_digest,
)
from ...image.image_config import RuntimeImage
from .config import (
    CiConfig,
    OverrideConfig,
    PlatformConfig,
    ProfileSelection,
    RunnerConfig,
)
from .facts import CiFacts, IntegrationFact, PytestFact

FRAMEWORK_ALIASES = {
    "llamafactory_v0": "lf",
    "llamafactory": "lf",
    "lf": "lf",
    "msswift": "swift",
    "swift": "swift",
}


class PlanError(DiagnosticError):
    """Raised when selected work cannot be compiled into a valid plan."""


@dataclass(frozen=True)
class PlanOptions:
    """Invocation options that select and shape one execution plan."""

    ci_type: str
    git_source: GitSource
    change_mode: str = "code"
    image_filter: str = ""
    target_filter: str = ""
    job_filter: str = ""

    def __post_init__(self) -> None:
        if self.ci_type not in PROFILE_NAMES:
            raise ValueError(f"unknown ci_type {self.ci_type!r}")


@dataclass(frozen=True)
class _SelectedImage:
    index: int
    image: RuntimeImage
    pytest_dirs: tuple[str, ...]
    integration_cases: tuple[str, ...]

    @property
    def has_tests(self) -> bool:
        return bool(self.pytest_dirs or self.integration_cases)


@dataclass(frozen=True)
class _ResolvedImageSelection:
    index: int
    image: ResolvedImage
    pytest_dirs: tuple[str, ...]
    integration_cases: tuple[str, ...]


@dataclass(frozen=True)
class _ResolvedScope:
    selections: tuple[_ResolvedImageSelection, ...]


@dataclass(frozen=True)
class _RunnerSelection:
    target: str
    capacity: int
    label: str

    @property
    def name(self) -> str:
        return f"{self.target}/{self.capacity}"


@dataclass
class _PytestGroup:
    device: str
    target: str
    image: ResolvedImage
    venv_name: str
    entries: dict[str, PytestFact] = field(default_factory=dict)
    max_ranks: int = 1


def _issue(path: str, message: str, code: str = "invalid-plan") -> Diagnostic:
    return Diagnostic(code=code, location=path, message=message)


def slugify(value: str) -> str:
    """Return a lowercase identifier safe for Job IDs."""
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "job"


def is_test_area_selected(
    test_areas: tuple[str, ...] | None,
    area_id: str,
) -> bool:
    """Return whether a legacy comma-style selection contains an area."""
    if test_areas is None:
        return True
    group = area_id.split("/", 1)[0]
    return area_id in test_areas or f"{group}/all" in test_areas


def _values(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        part for part in re.split(r"[,\s]+", value.strip()) if part
    ))


def _profile(config: CiConfig, name: str) -> list[ProfileSelection]:
    profile = config.profiles.get(name)
    if profile is None:
        raise PlanError([_issue(
            f"profiles.{name}",
            f"unknown profile {name!r}",
            "unknown-profile",
        )])
    return profile


def _platform(config: CiConfig, target: str) -> PlatformConfig:
    platform = config.platforms.get(target)
    if platform is None:
        raise PlanError([_issue(
            target,
            f"unknown target {target!r}",
            "unknown-target",
        )])
    return platform


def _runner_choice(
    runner: RunnerConfig,
    target: str,
    ranks: int,
) -> _RunnerSelection:
    capacities = sorted(
        capacity for capacity in set(runner.capacities)
        if capacity >= ranks
    )
    if not capacities:
        raise PlanError([_issue(
            f"platforms.{target}.runner.capacities",
            f"no runner capacity >= {ranks}",
            "missing-runner",
        )])
    capacity = capacities[0]
    label = runner.label or f"{runner.label_prefix}-{capacity}"
    return _RunnerSelection(target, capacity, label)


def _framework_key(framework: str | None) -> str | None:
    if not framework:
        return None
    return FRAMEWORK_ALIASES.get(framework, framework)


def _resolve_venv_name(
    config: CiConfig,
    override: OverrideConfig | None,
    model_type: str | None,
    framework: str | None,
) -> str:
    if override is not None and override.venv is not None:
        return override.venv

    framework = _framework_key(framework)
    if model_type and framework:
        combo = f"{model_type}_{framework}"
        if combo in config.venvs:
            return combo
    if framework in config.venvs:
        return framework
    if model_type in config.venvs:
        return model_type
    return "default"


def _venv_spec(config: CiConfig, name: str) -> VenvSpec:
    venv = config.venvs[name]
    return VenvSpec(
        name=name,
        python=config.python,
        requirements=tuple(venv.requirements),
        overrides=tuple(venv.overrides),
        extends=None,
    )


def _resolve_pytest_venv(
    config: CiConfig,
    path: str,
    model_type: str | None,
    framework: str | None,
) -> tuple[str, list[Diagnostic]]:
    """Resolve a pytest file's venv from its facts and config overrides."""
    name = _resolve_venv_name(
        config,
        config.tests.pytest.overrides.get(path),
        model_type,
        framework,
    )
    return name, []


def _integration_venv(
    config: CiConfig,
    suite_name: str,
    case: IntegrationFact,
) -> str:
    suite = config.tests.integration.get(suite_name)
    override = suite.overrides.get(case.case_id) if suite is not None else None
    return _resolve_venv_name(
        config,
        override,
        case.model_type,
        case.framework,
    )


def _select_profile_images(
    config: CiConfig,
    profile: list[ProfileSelection],
    profile_name: str,
    image_filter: str,
    target_filter: str,
) -> tuple[_SelectedImage, ...]:
    if image_filter and image_filter not in config.runtime_images:
        raise PlanError([_issue(
            "image_filter",
            f"unknown image {image_filter!r}",
            "unknown-image",
        )])

    selected: list[_SelectedImage] = []
    for index, entry in enumerate(profile):
        if image_filter and entry.image != image_filter:
            continue
        image = config.runtime_images.get(entry.image)
        if image is None:
            raise PlanError([_issue(
                f"profiles.{profile_name}[{index}].image",
                f"unknown image {entry.image!r}",
                "unknown-image",
            )])
        selected.append(_SelectedImage(
            index=index,
            image=image,
            pytest_dirs=tuple(entry.pytest_dirs or ()),
            integration_cases=tuple(entry.integration_cases or ()),
        ))

    if image_filter and not selected:
        raise PlanError([_issue(
            "image_filter",
            f"profile {profile_name!r} does not select {image_filter!r}",
            "unused-image-filter",
        )])

    targets = set(_values(target_filter))
    available_targets = {item.image.target for item in selected}
    unknown_targets = sorted(targets - available_targets)
    if unknown_targets:
        raise PlanError([
            _issue(
                target,
                f"target {target!r} is not selected by profile {profile_name!r}",
                "unknown-target",
            )
            for target in unknown_targets
        ])
    return tuple(
        item for item in selected
        if not targets or item.image.target in targets
    )


def _resolve_image(image: RuntimeImage) -> ResolvedImage:
    try:
        return ResolvedImage(
            image_id=image.image_id,
            target=image.target,
            kind=image.kind,
            ref=image.ref,
        )
    except ContractError as exc:
        raise PlanError([_issue(
            f"runtime_images.{image.image_id}.ref",
            str(exc),
            "invalid-image",
        )]) from exc


def _resolve_scope(
    config: CiConfig,
    profile: list[ProfileSelection],
    options: PlanOptions,
) -> _ResolvedScope:
    selections = _select_profile_images(
        config,
        profile,
        options.ci_type,
        options.image_filter,
        options.target_filter,
    )
    return _ResolvedScope(tuple(
        _ResolvedImageSelection(
            index=selection.index,
            image=_resolve_image(selection.image),
            pytest_dirs=selection.pytest_dirs,
            integration_cases=selection.integration_cases,
        )
        for selection in selections
        if selection.has_tests
    ))


def _required_container_images(
    config: CiConfig,
    options: PlanOptions,
) -> tuple[str, ...]:
    """Return container images needed by the active profile."""
    if options.change_mode != "code":
        return ()
    selected = _select_profile_images(
        config,
        _profile(config, options.ci_type),
        options.ci_type,
        options.image_filter,
        options.target_filter,
    )
    return tuple(sorted({
        item.image.image_id
        for item in selected
        if item.has_tests and item.image.kind == "container"
    }))


def _pytest_directory_selected(
    selected: tuple[str, ...],
    directory: str | None,
) -> bool:
    if "all" in selected:
        return True
    return directory is not None and directory in selected


def _integration_case_selected(
    selected: tuple[str, ...],
    case: IntegrationFact,
) -> bool:
    if "all" in selected:
        return True
    return f"{case.suite}/{case.case_id}" in selected


def _marker(device: str) -> str:
    if device == "cpu":
        return "cpu or (not npu and not multi_npu and not gpu and not multi_gpu)"
    return f"{device} or multi_{device}"


def _task_group_directory(fact: PytestFact) -> str:
    return fact.directory or "unit_tests"


def _claim_job_id(base: str, seen: set[str], suffix: str) -> str:
    if base not in seen:
        seen.add(base)
        return base
    candidate = slugify(f"{base}-{suffix}")
    index = 2
    while candidate in seen:
        candidate = slugify(f"{base}-{suffix}-{index}")
        index += 1
    seen.add(candidate)
    return candidate


def _runtime(
    config: CiConfig,
    device: str,
    target: str,
    ranks: int,
    image: ResolvedImage,
    venv_name: str,
    runner: _RunnerSelection,
) -> Runtime:
    return Runtime(
        device=device,
        target=target,
        ranks=ranks,
        runner_label=runner.label,
        container_options="--user root",
        image=image,
        venv=_venv_spec(config, venv_name),
    )


def _pytest_job(
    config: CiConfig,
    group: _PytestGroup,
    job_ids: set[str],
    issues: list[Diagnostic],
) -> Job | None:
    platform = _platform(config, group.target)
    try:
        runner = _runner_choice(platform.runner, group.target, group.max_ranks)
    except PlanError as exc:
        issues.extend(exc.issues)
        return None

    timeout = config.tests.pytest.timeout_minutes.get(group.device)
    if timeout is None:
        issues.append(_issue(
            f"tests.pytest.timeout_minutes.{group.device}",
            "missing pytest timeout",
            "missing-timeout",
        ))
        return None
    for fact in group.entries.values():
        override = config.tests.pytest.overrides.get(fact.path)
        if override is not None and override.timeout_minutes is not None:
            timeout = max(timeout, override.timeout_minutes)

    job_id = _claim_job_id(
        slugify(
            f"pytest-{group.device}-{group.image.image_id}-{group.venv_name}"
        ),
        job_ids,
        runner.name,
    )
    by_directory: dict[str, list[PytestFact]] = {}
    for fact in group.entries.values():
        by_directory.setdefault(_task_group_directory(fact), []).append(fact)
    marker = _marker(group.device)
    tasks = tuple(
        TestTask(
            id=f"{job_id}/{slugify(directory)}-{slugify(group.device)}",
            spec=PytestSpec(
                directory=directory,
                device_marker=marker,
                test_files=tuple(sorted(fact.path for fact in facts)),
            ),
        )
        for directory, facts in sorted(by_directory.items())
    )
    return Job(
        id=job_id,
        kind="pytest",
        allowed_skip_reasons=(),
        timeout_minutes=timeout,
        runtime=_runtime(
            config,
            group.device,
            group.target,
            group.max_ranks,
            group.image,
            group.venv_name,
            runner,
        ),
        tasks=tasks,
    )


def _pytest_jobs(
    config: CiConfig,
    facts: CiFacts,
    scope: _ResolvedScope,
    profile_name: str,
    issues: list[Diagnostic],
) -> list[Job]:
    groups: dict[tuple[str, str, str, str], _PytestGroup] = {}
    for selection in scope.selections:
        device = _platform(config, selection.image.target).device
        selected_facts = [
            fact for fact in facts.pytest
            if _pytest_directory_selected(selection.pytest_dirs, fact.directory)
            and device in fact.ranks_by_device
        ]
        seen_directories = {
            fact.directory or "unit_tests" for fact in selected_facts
        }
        for fact in selected_facts:
            venv_name, venv_issues = _resolve_pytest_venv(
                config,
                fact.path,
                fact.model_type,
                fact.framework,
            )
            issues.extend(venv_issues)
            key = (
                device,
                selection.image.target,
                selection.image.image_id,
                venv_name,
            )
            group = groups.setdefault(
                key,
                _PytestGroup(
                    device=device,
                    target=selection.image.target,
                    image=selection.image,
                    venv_name=venv_name,
                ),
            )
            group.entries.setdefault(fact.path, fact)
            group.max_ranks = max(
                group.max_ranks,
                fact.ranks_by_device[device],
            )

        for directory in selection.pytest_dirs:
            if directory == "all":
                continue
            if directory not in seen_directories:
                issues.append(_issue(
                    f"profiles.{profile_name}[{selection.index}].pytest_dirs",
                    f"pytest directory {directory!r} has no tests for "
                    f"{selection.image.target}",
                    "empty-pytest-directory",
                ))

    jobs: list[Job] = []
    job_ids: set[str] = set()
    for key in sorted(groups):
        job = _pytest_job(config, groups[key], job_ids, issues)
        if job is not None:
            jobs.append(job)
    return jobs


def _integration_jobs(
    config: CiConfig,
    facts: CiFacts,
    scope: _ResolvedScope,
    profile_name: str,
    issues: list[Diagnostic],
) -> list[Job]:
    jobs: list[Job] = []
    job_ids: set[str] = set()
    seen: set[tuple[str, str, str, str]] = set()
    cases_by_id = {
        f"{case.suite}/{case.case_id}": case
        for case in facts.integration
    }

    for selection in scope.selections:
        target = selection.image.target
        device = _platform(config, target).device
        for case in facts.integration:
            if not _integration_case_selected(selection.integration_cases, case):
                continue
            case_key = f"{case.suite}/{case.case_id}"
            if (
                "all" not in selection.integration_cases
                and case.device != device
            ):
                issues.append(_issue(
                    f"profiles.{profile_name}[{selection.index}]"
                    f".integration_cases.{case_key}",
                    f"case device {case.device!r} does not match {target!r}",
                    "integration-device-mismatch",
                ))
                continue
            if case.device != device:
                continue
            suite = config.tests.integration.get(case.suite)
            if suite is None:
                issues.append(_issue(
                    f"tests.integration.{case.suite}",
                    f"unknown integration suite {case.suite!r}",
                    "unknown-suite",
                ))
                continue
            dedupe = (
                case.suite,
                case.case_id,
                target,
                selection.image.image_id,
            )
            if dedupe in seen:
                continue
            seen.add(dedupe)
            platform = _platform(config, target)
            try:
                runner = _runner_choice(platform.runner, target, case.ranks)
            except PlanError as exc:
                issues.extend(exc.issues)
                continue
            timeout = suite.timeout_minutes.get(case.device)
            if timeout is None:
                issues.append(_issue(
                    f"tests.integration.{case.suite}.timeout_minutes.{case.device}",
                    "missing integration timeout",
                    "missing-timeout",
                ))
                continue
            override = suite.overrides.get(case.case_id)
            if override is not None and override.timeout_minutes is not None:
                timeout = max(timeout, override.timeout_minutes)
            venv_name = _integration_venv(config, case.suite, case)
            job_id = _claim_job_id(
                slugify(f"integration-{case.suite}-{case.case_id}"),
                job_ids,
                f"{target}-{selection.image.image_id}-{runner.name}",
            )
            jobs.append(Job(
                id=job_id,
                kind="integration",
                allowed_skip_reasons=(),
                timeout_minutes=timeout,
                runtime=_runtime(
                    config,
                    case.device,
                    target,
                    case.ranks,
                    selection.image,
                    venv_name,
                    runner,
                ),
                tasks=(TestTask(
                    id=f"{job_id}/run",
                    spec=IntegrationSpec(
                        suite=case.suite,
                        case_id=case.case_id,
                        framework=case.framework,
                        runner_script="tests/integration_tests/scripts/run_tests.py",
                    ),
                ),),
            ))

        for selected_case in selection.integration_cases:
            if selected_case == "all" or selected_case in cases_by_id:
                continue
            issues.append(_issue(
                f"profiles.{profile_name}[{selection.index}]"
                f".integration_cases.{selected_case}",
                f"unknown integration case {selected_case!r}",
                "unknown-case",
            ))
    return jobs


def _create_test_jobs(
    config: CiConfig,
    scope: _ResolvedScope,
    facts: CiFacts,
    profile_name: str,
) -> tuple[Job, ...]:
    issues: list[Diagnostic] = []
    jobs = [
        *_pytest_jobs(config, facts, scope, profile_name, issues),
        *_integration_jobs(config, facts, scope, profile_name, issues),
    ]
    if issues:
        raise PlanError(issues)
    return tuple(sorted(jobs, key=lambda job: job.id))


def build_execution_plan(
    *,
    ci_type: str,
    change_mode: str,
    git_source: GitSource,
    jobs: Iterable[Job],
) -> ExecutionPlan:
    plan = ExecutionPlan(
        plan_id="",
        ci_type=ci_type,
        change_mode=change_mode,
        git_source=git_source,
        jobs=tuple(jobs),
    )
    return replace(plan, plan_id=plan_digest(plan))


def _apply_final_job_filter(
    jobs: Iterable[Job],
    job_filter: str,
) -> tuple[Job, ...]:
    source_jobs = tuple(jobs)
    values = _values(job_filter)
    if not values:
        return source_jobs
    wanted = set(values)
    unknown = sorted(wanted - {job.id for job in source_jobs})
    if unknown:
        raise PlanError([
            _issue(value, f"job {value!r} is not in the full plan", "unknown-job")
            for value in unknown
        ])
    return tuple(job for job in source_jobs if job.id in wanted)


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def source_for(
    root: Path,
    *,
    repository: str = "",
    ref: str = "",
    sha: str = "",
) -> GitSource:
    return GitSource(
        repository=repository or _git(root, "config", "--get", "remote.origin.url"),
        git_ref=ref or _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        commit_sha=sha or _git(root, "rev-parse", "HEAD"),
    )


def build_plan(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
) -> ExecutionPlan:
    if options.change_mode not in CHANGE_MODES:
        raise ValueError(f"unknown change mode {options.change_mode!r}")
    profile = _profile(config, options.ci_type)
    if options.change_mode != "code":
        return build_execution_plan(
            ci_type=options.ci_type,
            change_mode=options.change_mode,
            git_source=options.git_source,
            jobs=(),
        )
    scope = _resolve_scope(config, profile, options)
    jobs = _create_test_jobs(config, scope, facts, options.ci_type)
    return build_execution_plan(
        ci_type=options.ci_type,
        change_mode=options.change_mode,
        git_source=options.git_source,
        jobs=_apply_final_job_filter(jobs, options.job_filter),
    )


def build_planner_output(
    *,
    errors: Iterable[Diagnostic] = (),
    plan: ExecutionPlan | None = None,
) -> PlannerOutput:
    values = tuple(errors)
    if plan is None and not values:
        values = (_issue("planner", "planner produced no plan", "missing-plan"),)
    return PlannerOutput(
        schema_version=SCHEMA_VERSION,
        errors=values,
        plan=plan,
        status="ready" if plan is not None and not values else "failed",
    )


def planner_output_for(
    config: CiConfig,
    facts: CiFacts,
    options: PlanOptions,
    *,
    issues: Iterable[Diagnostic] = (),
) -> PlannerOutput:
    values = tuple(issues)
    if values:
        return build_planner_output(errors=values)
    try:
        plan = build_plan(config, facts, options)
    except PlanError as exc:
        return build_planner_output(errors=exc.issues)
    return build_planner_output(plan=plan)
