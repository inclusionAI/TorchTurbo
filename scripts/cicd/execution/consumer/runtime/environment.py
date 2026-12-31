#!/usr/bin/env python3
"""Install job dependencies into the interpreter that runs the job."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ....contracts.planner_contract import EnvSpec
from ..process import run_stream

CPU_TORCH_VERSION = os.environ.get("CI_CPU_TORCH_VERSION", "2.10.0")
COMMAND_TIMEOUT_SECONDS = 6 * 60 * 60


def task_environment() -> dict[str, str]:
    """Return the environment for job subprocesses without the CI tooling path."""
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    return environment


def install_dependencies(root: Path, device: str, log_path: Path, spec: EnvSpec) -> None:
    """Install one job's dependencies into the interpreter running the job."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[env] installing {spec.name} dependencies with pip", flush=True)
    if device == "cpu":
        _install(root, log_path, [f"torch=={CPU_TORCH_VERSION}"])

    with tempfile.TemporaryDirectory() as directory:
        constraints = Path(directory) / "ci-constraints.txt"
        constraints.write_text(_constraints(device), encoding="utf-8")
        for requirements in spec.requirements:
            args = ["-r", str(root / requirements), "-c", str(constraints)]
            _install(root, log_path, args)
        for package in spec.overrides:
            _install(root, log_path, [package, "-c", str(constraints)])

    _install(root, log_path, ["--no-build-isolation", "--no-deps", "-e", str(root)])
    print("[env] dependencies installed", flush=True)


def _constraints(device: str) -> str:
    """Pin the torch and numpy already present so requirements cannot replace them."""
    packages = ["torch", "numpy"] if device != "cpu" else ["torch"]
    code = (
        "import importlib.metadata as m, sys\n"
        "names = sys.argv[1:]\n"
        "for name in names:\n"
        "    try: print(f'{name}=={m.version(name)}')\n"
        "    except m.PackageNotFoundError: pass\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, *packages],
        env=task_environment(),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def _install(root: Path, log_path: Path, args: list[str]) -> None:
    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args]
    rc, _ = run_stream(
        command,
        cwd=root,
        environment=task_environment(),
        log_path=log_path,
        timeout_seconds=COMMAND_TIMEOUT_SECONDS,
    )
    if rc != 0:
        raise RuntimeError(f"command failed with rc={rc}: {' '.join(command)}")
