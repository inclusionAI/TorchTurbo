"""Resolve model and dataset inputs for an integration case."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DOWNLOAD_ENV = "CI_MODEL_DATASET_DOWNLOAD"
SOURCE_ENV = "CI_MODEL_DATASET_SOURCE"
REMOTE_SOURCES = {"huggingface", "modelscope"}
SOURCE_KINDS = {"local", *REMOTE_SOURCES}
TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}


class ModelDatasetError(ValueError):
    """Raised when a model, tokenizer, or dataset cannot be resolved."""


def allow_download_from_env(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    if DOWNLOAD_ENV in env:
        return env[DOWNLOAD_ENV].strip().lower() in TRUE_VALUES
    if env.get("GITHUB_EVENT_NAME") in {"schedule", "workflow_dispatch"}:
        return True
    return env.get("HF_HUB_OFFLINE", "").strip().lower() in FALSE_VALUES


def resolve_model_dataset_args(
    args: Mapping[str, Any],
    *,
    framework: str,
    root: Path,
    allow_download: bool = False,
    environ: Mapping[str, str] | None = None,
    preferred_source: str | None = None,
    prefer_remote: bool = False,
) -> tuple[dict[str, Any], tuple[dict[str, str], ...]]:
    """Return a copy of ``args`` with model and dataset paths made local."""
    env = os.environ if environ is None else environ
    if preferred_source is not None:
        preferred_source = preferred_source.strip().lower() or None
        if preferred_source not in SOURCE_KINDS:
            raise ModelDatasetError(
                f"preferred source must be one of {sorted(SOURCE_KINDS)}"
            )
    resolved = dict(args)
    evidence: list[dict[str, str]] = []
    fields = (
        ("model" if framework == "swift" else "model_name_or_path", "model"),
        ("tokenizer", "tokenizer"),
        ("dataset" if framework == "swift" else "dataset_dir", "dataset"),
    )
    for field, role in fields:
        if field in resolved:
            resolved[field] = _resolve_value(
                resolved[field],
                field=field,
                role=role,
                root=root,
                allow_download=allow_download,
                env=env,
                evidence=evidence,
                preferred_source=preferred_source,
                prefer_remote=prefer_remote,
            )
    return resolved, tuple(evidence)


def _resolve_value(
    value: Any,
    *,
    field: str,
    role: str,
    root: Path,
    allow_download: bool,
    env: Mapping[str, str],
    evidence: list[dict[str, str]],
    preferred_source: str | None,
    prefer_remote: bool,
) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping) or _is_source_list(value):
        candidates = _select_candidates(
            _candidate_specs(value, field),
            field=field,
            preferred_source=preferred_source,
            prefer_remote=prefer_remote,
        )
        errors: list[str] = []
        for index, candidate in enumerate(candidates):
            try:
                path, source, revision = _resolve_spec(
                    candidate,
                    field=field,
                    role=role,
                    root=root,
                    allow_download=allow_download,
                    env=env,
                )
            except ModelDatasetError as exc:
                errors.append(str(exc))
                continue
            item = {"field": field, "source": source, "path": str(path)}
            if revision:
                item["revision"] = revision
            if index:
                item["fallback"] = "true"
            evidence.append(item)
            return str(path)
        raise ModelDatasetError(
            f"{field}: all configured sources failed: " + " | ".join(errors)
        )
    if isinstance(value, list):
        return [
            _resolve_value(
                item,
                field=f"{field}[{index}]",
                role=role,
                root=root,
                allow_download=allow_download,
                env=env,
                evidence=evidence,
                preferred_source=preferred_source,
                prefer_remote=prefer_remote,
            )
            for index, item in enumerate(value)
        ]
    if not isinstance(value, str):
        raise ModelDatasetError(f"{field}: expected a path or source mapping")
    path = _local_path(value, root=root, field=field)
    evidence.append({"field": field, "source": "local", "path": str(path)})
    return str(path)


def _is_source_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, Mapping) for item in value)
    )


def _candidate_specs(value: Any, field: str) -> list[Mapping[str, Any]]:
    specs = [value] if isinstance(value, Mapping) else list(value)
    if any("fallback" in spec for spec in specs):
        raise ModelDatasetError(
            f"{field}: use an ordered source list instead of fallback"
        )
    return [dict(spec) for spec in specs]


def _select_candidates(
    candidates: list[Mapping[str, Any]],
    *,
    field: str,
    preferred_source: str | None,
    prefer_remote: bool,
) -> list[Mapping[str, Any]]:
    sources: list[str] = []
    for candidate in candidates:
        source = str(candidate.get("source", "")).strip().lower()
        if source not in SOURCE_KINDS:
            raise ModelDatasetError(
                f"{field}.source must be one of {sorted(SOURCE_KINDS)}; "
                "use a plain string for a local path"
            )
        sources.append(source)

    if preferred_source is not None:
        selected = [
            candidate
            for candidate, source in zip(candidates, sources)
            if source == preferred_source
        ]
        if not selected:
            raise ModelDatasetError(
                f"{field}: source {preferred_source!r} is not configured; "
                f"available sources={sources}"
            )
        return selected
    if prefer_remote:
        selected = [
            candidate
            for candidate, source in zip(candidates, sources)
            if source in REMOTE_SOURCES
        ]
        if selected:
            return selected
    return candidates


def _resolve_spec(
    spec: Mapping[str, Any],
    *,
    field: str,
    role: str,
    root: Path,
    allow_download: bool,
    env: Mapping[str, str],
) -> tuple[Path, str, str | None]:
    source = str(spec.get("source", "")).strip().lower()
    if source == "local":
        raw_path = spec.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ModelDatasetError(f"{field}.path is required for source=local")
        return _local_path(raw_path, root=root, field=field), source, None
    if source not in REMOTE_SOURCES:
        raise ModelDatasetError(
            f"{field}.source must be one of {sorted(SOURCE_KINDS)}; "
            "use a plain string for a local path"
        )

    repo, revision = spec.get("repo"), spec.get("revision")
    if not repo:
        raise ModelDatasetError(f"{field}.repo is required")
    if not revision:
        raise ModelDatasetError(f"{field}.revision is required for a remote source")
    filename = spec.get("file")
    path = _remote(
        source,
        str(repo),
        str(revision),
        filename,
        role=role,
        allow_download=allow_download,
        env=env,
    )
    return path, source, str(revision)


def _local_path(value: str, *, root: Path, field: str) -> Path:
    path = Path(value).expanduser()
    path = path if path.is_absolute() else root / path
    if not path.exists():
        raise ModelDatasetError(f"{field}: path does not exist: {path}")
    return path.absolute()


def _remote(
    source: str,
    repo: str,
    revision: str,
    filename: str | None,
    *,
    role: str,
    allow_download: bool,
    env: Mapping[str, str],
) -> Path:
    try:
        if source == "huggingface":
            from huggingface_hub import snapshot_download

            result = snapshot_download(
                repo_id=repo,
                repo_type="dataset" if role == "dataset" else "model",
                revision=revision,
                cache_dir=env.get("HF_HUB_CACHE") or None,
                allow_patterns=[filename] if filename else None,
                local_files_only=not allow_download,
            )
        else:
            from modelscope import snapshot_download

            kwargs: dict[str, Any] = {
                "model_id": repo,
                "revision": revision,
                "local_files_only": not allow_download,
            }
            if env.get("MODELSCOPE_CACHE"):
                kwargs["cache_dir"] = env["MODELSCOPE_CACHE"]
            if role == "dataset":
                kwargs["repo_type"] = "dataset"
            if filename:
                kwargs["allow_file_pattern"] = filename
            result = snapshot_download(**kwargs)
    except Exception as exc:
        raise ModelDatasetError(
            f"cannot resolve {source} {repo!r}@{revision}: {exc}"
        ) from exc
    return _remote_file(Path(result), filename)


def _remote_file(result: Path, filename: str | None) -> Path:
    if filename is None:
        return result
    candidate = result / filename
    if candidate.is_file():
        return candidate
    raise ModelDatasetError(f"remote file {filename!r} is missing from {result}")
