"""Task command construction and result artifact helpers."""

from __future__ import annotations

import os
import shlex
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from ...contracts.executor_contract import TaskEvidence
from ...contracts.planner_contract import IntegrationSpec, Job, PytestSpec
from .runtime.venv_manager import Venv

TRANSIENT_DIRS = ("training", "initial_checkpoint", "tensorboard")
MODEL_DATASET_DIR = Path("scripts/ci/execution/consumer/runtime")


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
    options = ["--suite", spec.suite, "--platform", job.runtime.device, "--ngpu", str(job.runtime.ranks)]
    options += ["--test_name", spec.case_id, "--skip-install", "--forbid-update-golden"]
    options += ["--output-dir", str(output_dir / "integration"), *spec.runner_args]
    return [str(venv.python), str(root / spec.runner_script), *options]


def integration_environment(venv: Venv, root: Path) -> dict[str, str]:
    env = venv.environment()
    import_root = str(root / MODEL_DATASET_DIR)
    env["PYTHONPATH"] = os.pathsep.join(value for value in (import_root, env.get("PYTHONPATH")) if value)
    return env


def prune_integration_artifacts(output_dir: Path) -> None:
    integration = output_dir / "integration"
    if not integration.is_dir():
        return
    for name in TRANSIENT_DIRS:
        for path in integration.glob(f"*/*/{name}"):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
