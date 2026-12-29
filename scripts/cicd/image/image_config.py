"""Load and validate image definitions from CI configuration."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..tools.changed_files import is_dockerfile_path, normalize_repo_path
from ..tools.json_io import content_digest

_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


class ImageError(ValueError):
    """Raised when image configuration is invalid."""


def context_of(dockerfile: str) -> str:
    """Return the build context directory of one Dockerfile."""
    return Path(dockerfile).parent.as_posix()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _context_files(root: Path, context: str) -> dict[str, str]:
    """Return one content digest per file in the build context."""
    files: dict[str, str] = {}
    for directory, dirnames, filenames in os.walk(root / context):
        current = Path(directory)
        for name in dirnames + filenames:
            path = current / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                files[relative] = f"symlink:{os.readlink(path)}"
            elif path.is_dir():
                continue
            elif path.is_file():
                try:
                    files[relative] = _file_digest(path)
                except OSError as exc:
                    raise ImageError(
                        f"cannot read build context file {relative}: {exc}"
                    ) from exc
            else:
                raise ImageError(f"unsupported build context entry: {relative}")
    return files


@dataclass(frozen=True)
class RuntimeImage:
    image_id: str
    target: str
    kind: str
    ref: str = ""


@dataclass(frozen=True)
class ImageConfig:
    kind: str
    ref: str = ""
    build: dict[str, Any] | None = None
    publish: dict[str, Any] | None = None


@dataclass(frozen=True)
class ImageSpec:
    image_id: str
    target: str
    repository: str
    alias: str
    dockerfile: str
    platform: str
    content_hash: str
    ci_build_args: Mapping[str, str] = field(default_factory=dict)

    @property
    def context(self) -> str:
        return context_of(self.dockerfile)

    @property
    def content_tag(self) -> str:
        prefix = self.alias.removesuffix("-base")
        return f"{prefix}-{self.content_hash.removeprefix('sha256:')[:12]}"

    @property
    def content_ref(self) -> str:
        return f"{self.repository}:{self.content_tag}"


def split_reference(ref: str) -> tuple[str, str]:
    if "@" in ref:
        raise ImageError("image reference must be a tag reference, not a digest")
    slash, colon = ref.rfind("/"), ref.rfind(":")
    if colon <= slash:
        raise ImageError(f"image reference needs an explicit tag: {ref!r}")
    repository, alias = ref[:colon], ref[colon + 1 :]
    if not repository or not alias or not _TAG.fullmatch(alias):
        raise ImageError(f"invalid image reference: {ref!r}")
    return repository, alias


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ImageError(f"{where} must be a mapping")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ImageError(f"{where} must be a non-empty string")
    return value


def build_image_spec(
    root: Path,
    *,
    image_id: str,
    target: str,
    where: str,
    image: ImageConfig,
) -> ImageSpec:
    build = _mapping(image.build, f"{where}.build")
    publish = _mapping(image.publish, f"{where}.publish")
    repository, alias = split_reference(
        _text(publish.get("ref"), f"{where}.publish.ref")
    )
    dockerfile = normalize_repo_path(
        _text(build.get("dockerfile"), f"{where}.build.dockerfile")
    )
    if not is_dockerfile_path(dockerfile):
        raise ImageError(f"{where}.build.dockerfile must be docker/**/Dockerfile*")
    if not (root / dockerfile).is_file():
        raise ImageError(f"dockerfile does not exist: {dockerfile}")
    platform = _text(build.get("platform"), f"{where}.build.platform")
    build_args = _mapping(
        build.get("ci_build_args") or {}, f"{where}.build.ci_build_args"
    )
    return ImageSpec(
        image_id=image_id,
        target=target,
        repository=repository,
        alias=alias,
        dockerfile=dockerfile,
        platform=platform,
        content_hash=content_digest(
            {
                "platform": platform,
                "context": _context_files(root, context_of(dockerfile)),
            }
        ),
        ci_build_args={str(key): str(value) for key, value in build_args.items()},
    )
