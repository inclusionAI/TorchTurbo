#!/usr/bin/env python3
"""Classify changed files into the CI change kind."""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from pathlib import Path, PurePosixPath

DOC_DIRS = frozenset({"docs"})
DOC_ROOT_NAMES = frozenset(
    {
        "AGENTS.md",
        "CHANGELOG.md",
        "CHANGELOG.rst",
        "CLAUDE.md",
        "CONTRIBUTING.md",
        "README_zh.md",
    }
)
DOC_NAMES = frozenset({"LICENSE", "NOTICE"})
README_NAMES = frozenset({"readme", "readme.md", "readme.rst", "readme.adoc"})
IMAGE_ROOT = "docker"
# Build context of the configured NPU image; extend when ci_config.yml adds one.
IMAGE_CONTEXT = "docker/npu"


def normalize_repo_path(path: str) -> str:
    """Return a repository-relative path with POSIX separators."""
    return path.strip().replace("\\", "/").removeprefix("./")


def _parsed_path(path: str) -> PurePosixPath | None:
    normalized = normalize_repo_path(path)
    return PurePosixPath(normalized) if normalized else None


def is_docs_path(path: str) -> bool:
    """Return whether one repository-relative path is documentation-only."""
    parsed = _parsed_path(path)
    if parsed is None:
        return False
    if (parsed.parts and parsed.parts[0] in DOC_DIRS) or parsed.name in DOC_NAMES:
        return True
    if len(parsed.parts) == 1 and parsed.name in DOC_ROOT_NAMES:
        return True
    return parsed.name.lower() in README_NAMES


def is_dockerfile_path(path: str) -> bool:
    """Return whether one path is a Dockerfile that triggers an image build."""
    parsed = _parsed_path(path)
    if parsed is None or not parsed.parts:
        return False
    return parsed.parts[0] == IMAGE_ROOT and parsed.name.startswith("Dockerfile")


def is_under(path: str, directory: str) -> bool:
    """Return whether one path sits inside one directory."""
    parsed = _parsed_path(path)
    if parsed is None:
        return False
    return parsed.as_posix().startswith(f"{directory}/")


def is_image_path(path: str) -> bool:
    """Return whether one path belongs to the container image build surface."""
    return is_under(path, IMAGE_CONTEXT)


def has_code_changes(paths: Iterable[str]) -> bool:
    """Return whether any non-image, non-doc file changed."""
    return any(
        not is_image_path(path) and not is_docs_path(path)
        for path in paths
        if path.strip()
    )


class ChangeKind(str, Enum):
    """Change kind selected from repository changes."""

    CODE = "code"
    DOCS_ONLY = "docs_only"
    IMAGE = "image"
    MIXED = "mixed"


def classify_changes(paths: Iterable[str], *, root: Path) -> ChangeKind:
    """Select image, code, mixed, or docs-only changes."""
    values = [normalize_repo_path(path) for path in paths if path.strip()]
    if not values:
        return ChangeKind.CODE

    # A Dockerfile that no longer exists cannot be built, so it counts as code
    # and the planner rejects a ci_config.yml that still maps it.
    deleted = {
        path
        for path in values
        if is_dockerfile_path(path) and not (root / path).is_file()
    }
    present = [path for path in values if path not in deleted]
    has_code = has_code_changes(present) or bool(deleted)
    has_image = any(is_image_path(path) for path in present)
    if has_image and has_code:
        return ChangeKind.MIXED
    if has_image:
        return ChangeKind.IMAGE
    return ChangeKind.CODE if has_code else ChangeKind.DOCS_ONLY
