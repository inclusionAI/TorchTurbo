"""Task command construction and result artifact helpers."""

from __future__ import annotations

import os
import shlex
import xml.etree.ElementTree as ET
from pathlib import Path

from ...contracts.executor_contract import TaskEvidence
from ...contracts.planner_contract import IntegrationSpec, Job, PytestSpec
from .runtime.venv_manager import Venv

def pytest_command(venv: Venv, spec: PytestSpec, junit: Path) -> list[str]:
    args = shlex.split(os.environ.get("PYTEST_ARGS", "-v --durations=20"))
    options = ["--continue-on-collection-errors", f"--junitxml={junit}"]
    if spec.pytest_marker:
        options += ["-m", spec.pytest_marker]
    return [str(venv.python), "-m", "pytest", *args, *options, *spec.paths]


def _suites(path: Path) -> list[ET.Element]:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return []
    return [root] if root.tag == "testsuite" else root.findall("testsuite")


def merge_junit_reports(paths: list[Path], output: Path) -> None:
    merged = ET.Element("testsuites")
    for path in paths:
        merged.extend(_suites(path))
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(merged).write(output, encoding="utf-8", xml_declaration=True)


def pytest_evidence(path: Path) -> TaskEvidence:
    suites = _suites(path)

    def count(key: str) -> int:
        return sum(int(suite.get(key, 0)) for suite in suites)

    return TaskEvidence(*(count(key) for key in ("tests", "failures", "errors", "skipped")))


def integration_command(
    venv: Venv,
    spec: IntegrationSpec,
    job: Job,
    *,
    root: Path,
    output_dir: Path,
) -> list[str]:
    options = ["--suite", spec.suite, "--platform", job.runtime.device]
    options += ["--path", spec.case_id, "--skip-install", *spec.runner_args]
    wrapper = root / "scripts/cicd/execution/consumer/runtime/integration_runner.py"
    return [
        str(venv.python),
        str(wrapper),
        "--asset-root",
        str(root),
        "--asset-case-id",
        spec.case_id,
        "--asset-framework",
        spec.framework,
        "--asset-ranks",
        str(job.runtime.ranks),
        "--collect-dir",
        str(output_dir / "integration"),
        "--runner-script",
        spec.runner_script,
        *options,
    ]


def integration_environment(venv: Venv, root: Path) -> dict[str, str]:
    env = venv.environment()
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(root), env.get("PYTHONPATH")) if value
    )
    return env
