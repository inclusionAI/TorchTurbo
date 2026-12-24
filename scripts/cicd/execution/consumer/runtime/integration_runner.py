#!/usr/bin/env python3
"""Resolve online integration assets, run integration tests, and collect artifacts."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.cicd.execution.consumer.runtime.model_dataset import (  # noqa: E402
    SOURCE_ENV,
    resolve_model_dataset_args,
)

DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"
TRANSIENT_DIRS = ("training", "initial_checkpoint", "tensorboard")


def _parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--asset-case-id", required=True)
    parser.add_argument("--asset-framework", required=True)
    parser.add_argument("--asset-ranks", type=int, required=True)
    parser.add_argument("--collect-dir", type=Path, required=True)
    parser.add_argument("--runner-script", required=True)
    return parser.parse_known_args(argv)


def _config_env(document: dict[str, Any]) -> None:
    env_vars = document.get("ENV_VARS", {})
    if not isinstance(env_vars, dict):
        raise TypeError("ENV_VARS must be a mapping")
    for key, value in env_vars.items():
        os.environ[str(key)] = (
            str(value).lower() if isinstance(value, bool) else str(value)
        )


def _enable_online_downloads() -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["HF_DATASETS_OFFLINE"] = "0"
    os.environ.setdefault("HF_ENDPOINT", DEFAULT_HF_ENDPOINT)


def _collect_outputs(
    source_root: Path,
    collect_dir: Path,
    case_id: str,
    before: set[Path],
) -> None:
    if not source_root.is_dir():
        return
    for run_dir in sorted(set(source_root.iterdir()) - before):
        if not run_dir.is_dir():
            continue
        destination = collect_dir / case_id / run_dir.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            run_dir,
            destination,
            ignore=shutil.ignore_patterns(*TRANSIENT_DIRS),
        )


def main(argv: list[str] | None = None) -> int:
    args, runner_args = _parse_args(argv)
    import yaml

    integration_root = args.asset_root / "tests" / "integration_tests"
    config_path = (
        integration_root / "cases" / args.asset_case_id / "config.yaml"
    )
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(
        document.get("TRAIN_ARGS"), dict
    ):
        raise TypeError(f"{config_path}: TRAIN_ARGS must be a mapping")
    if document.get("UPDATE_GOLDEN") is not False:
        raise ValueError(f"{config_path}: CI must not update golden values")
    launch_args = document.get("LAUNCH_ARGS")
    if not isinstance(launch_args, dict):
        raise TypeError(f"{config_path}: LAUNCH_ARGS must be a mapping")
    nproc_per_node = int(launch_args.get("nproc_per_node", 1))
    if nproc_per_node > args.asset_ranks:
        raise ValueError(
            f"{config_path}: LAUNCH_ARGS.nproc_per_node={nproc_per_node} "
            f"exceeds available devices ({args.asset_ranks})"
        )

    _config_env(document)
    _enable_online_downloads()
    source = os.environ.get(SOURCE_ENV, "").strip().lower() or None
    resolved, evidence = resolve_model_dataset_args(
        document["TRAIN_ARGS"],
        framework=args.asset_framework,
        root=integration_root,
        allow_download=True,
        environ=os.environ,
        preferred_source=source,
        prefer_remote=True,
    )
    for item in evidence:
        print(
            f"[cicd] asset {item['field']}: {item['source']} -> {item['path']}",
            flush=True,
        )

    model_key = (
        "model" if args.asset_framework == "swift" else "model_name_or_path"
    )
    dataset_key = (
        "dataset" if args.asset_framework == "swift" else "dataset_dir"
    )
    model_path = resolved.get(model_key)
    dataset_path = resolved.get(dataset_key)
    if isinstance(model_path, str):
        runner_args += ["--model-path", model_path]
    if isinstance(dataset_path, str):
        runner_args += ["--dataset-path", dataset_path]

    runner = args.asset_root / args.runner_script
    source_root = integration_root / "outputs" / args.asset_case_id
    before = set(source_root.iterdir()) if source_root.is_dir() else set()
    try:
        completed = subprocess.run(
            [sys.executable, str(runner), *runner_args],
            cwd=args.asset_root,
            check=False,
        )
    finally:
        _collect_outputs(source_root, args.collect_dir, args.asset_case_id, before)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
