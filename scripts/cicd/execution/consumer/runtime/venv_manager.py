#!/usr/bin/env python3
"""Create and manage per-job pip virtualenvs for CI jobs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ....contracts.planner_contract import VenvSpec
from ..process import run_stream

CPU_TORCH_VERSION = os.environ.get("CI_CPU_TORCH_VERSION", "2.10.0")
COMMAND_TIMEOUT_SECONDS = 6 * 60 * 60


@dataclass(frozen=True)
class Venv:
    path: Path
    python: Path
    spec: VenvSpec

    def environment(self) -> dict[str, str]:
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.update(
            {
                "VIRTUAL_ENV": str(self.path),
                "PYTHONNOUSERSITE": "1",
                "PATH": f"{self.path / 'bin'}:{env.get('PATH', '')}",
            }
        )
        return env


class VenvManager:
    """Build the venv selected by one Job."""

    def __init__(self, root: Path, venv_root: Path, device: str, log_path: Path, spec: VenvSpec) -> None:
        self.root = root
        self.venv_root = venv_root
        self.device = device
        self.log_path = log_path
        self.spec = spec

    def ensure(self) -> Venv:
        target = self.venv_root / self.spec.name
        if target.exists():
            shutil.rmtree(target)
        venv = Venv(path=target, python=target / "bin" / "python", spec=self.spec)
        self._install(venv)
        return venv

    def _install(self, venv: Venv) -> None:
        target = venv.path
        self.venv_root.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[venv] creating {target.name} with pip", flush=True)
        command = [sys.executable, "-m", "venv"]
        if self.device != "cpu":
            command.append("--system-site-packages")
        command.append(str(target))
        self._run(command, cwd=self.root, environment=os.environ.copy())

        environment = venv.environment()
        if self.device == "cpu":
            self._install_packages(venv, [f"torch=={CPU_TORCH_VERSION}"])

        constraints = target / "ci-constraints.txt"
        constraints.write_text(self._constraints(venv, environment), encoding="utf-8")
        for requirements in self.spec.requirements:
            args = ["-r", str(self.root / requirements), "-c", str(constraints)]
            self._install_packages(venv, args)
        for package in self.spec.overrides:
            self._install_packages(venv, [package, "-c", str(constraints)])

        self._install_packages(venv, ["--no-build-isolation", "--no-deps", "-e", str(self.root)])
        print(f"[venv] ready: {target}", flush=True)

    def _constraints(self, venv: Venv, environment: dict[str, str]) -> str:
        packages = ["torch", "numpy"] if self.device != "cpu" else ["torch"]
        code = (
            "import importlib.metadata as m, sys\n"
            "names = sys.argv[1:]\n"
            "for name in names:\n"
            "    try: print(f'{name}=={m.version(name)}')\n"
            "    except m.PackageNotFoundError: pass\n"
        )
        result = subprocess.run(
            [str(venv.python), "-c", code, *packages],
            cwd=self.root,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout

    def _install_packages(self, venv: Venv, args: list[str]) -> None:
        command = [str(venv.python), "-m", "pip", "install", "--disable-pip-version-check", *args]
        self._run(command, cwd=self.root, environment=venv.environment())

    def _run(self, command: list[str], cwd: Path, environment: dict[str, str]) -> None:
        rc, _ = run_stream(
            command,
            cwd=cwd,
            environment=environment,
            log_path=self.log_path,
            timeout_seconds=COMMAND_TIMEOUT_SECONDS,
        )
        if rc != 0:
            raise RuntimeError(f"command failed with rc={rc}: {' '.join(command)}")
