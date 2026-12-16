"""Select container images affected by CI changes."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..tools.changed_files import is_dockerfile_path, normalize_repo_path
from .image_config import ImageError, ImageSpec


def deleted_dockerfiles(
    changed_files: Iterable[str],
    *,
    root: Path,
) -> list[str]:
    """Return changed Dockerfiles that no longer exist in the checkout."""
    changed = {normalize_repo_path(value) for value in changed_files}
    changed.discard("")
    return sorted(
        path
        for path in changed
        if is_dockerfile_path(path) and not (root / path).is_file()
    )


def select_changed_images(
    specs: Iterable[ImageSpec],
    *,
    changed_files: Iterable[str],
    root: Path | None = None,
) -> list[ImageSpec]:
    """Return configured images whose existing Dockerfile changed."""
    specs = tuple(specs)
    changed = {normalize_repo_path(value) for value in changed_files}
    changed.discard("")
    if root is not None:
        changed = {
            path
            for path in changed
            if not is_dockerfile_path(path) or (root / path).is_file()
        }
    by_dockerfile = {spec.dockerfile: spec for spec in specs}
    unmatched = sorted(path for path in changed if is_dockerfile_path(path) and path not in by_dockerfile)
    if unmatched:
        raise ImageError(
            "changed Dockerfiles are not mapped to "
            "platforms.*.images.*.build.dockerfile "
            "in scripts/ci/config/ci_config.yml: " + ", ".join(unmatched)
        )
    selected = {by_dockerfile[path].image_id: by_dockerfile[path] for path in changed if path in by_dockerfile}
    return sorted(selected.values(), key=lambda spec: spec.image_id)
