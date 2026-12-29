"""Select container images affected by CI changes."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..tools.changed_files import (
    is_dockerfile_path,
    is_under,
    normalize_repo_path,
)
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
    allow_unmapped: bool = False,
) -> list[ImageSpec]:
    """Return every configured image whose build context changed."""
    specs = tuple(specs)
    unmatched = unmapped_dockerfiles(
        specs,
        changed_files=changed_files,
        root=root,
    )
    if unmatched and not allow_unmapped:
        raise ImageError(
            "changed Dockerfiles are not mapped to "
            "platforms.*.images.*.build.dockerfile "
            "in scripts/cicd/config/ci_config.yml: " + ", ".join(unmatched)
        )
    changed = {normalize_repo_path(value) for value in changed_files}
    changed.discard("")
    if root is not None:
        changed = {
            path
            for path in changed
            if not is_dockerfile_path(path) or (root / path).is_file()
        }
    # Every image sharing a context hashes the same files, so a context change
    # invalidates all of them and each one needs its own rebuild.
    selected: dict[str, ImageSpec] = {}
    for path in changed:
        for spec in specs:
            if is_under(path, spec.context):
                selected[spec.image_id] = spec
    return sorted(selected.values(), key=lambda spec: spec.image_id)


def unmapped_dockerfiles(
    specs: Iterable[ImageSpec],
    *,
    changed_files: Iterable[str],
    root: Path | None = None,
) -> list[str]:
    """Return existing changed Dockerfiles that are not mapped in CI config."""
    specs = tuple(specs)
    changed = {normalize_repo_path(value) for value in changed_files}
    changed.discard("")
    if root is not None:
        changed = {
            path
            for path in changed
            if not is_dockerfile_path(path) or (root / path).is_file()
        }
    mapped = {spec.dockerfile for spec in specs}
    return sorted(
        path
        for path in changed
        if is_dockerfile_path(path) and path not in mapped
    )
