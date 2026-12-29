"""Compute image content tags, resolve bindings, build, and promote."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from ..contracts.image_contract import ImageBuildResult, ResolvedImage
from .image_config import ImageSpec
from .registry import Registry, RegistryError

_GIT_USER_AGENT_PATCH = (
    "ARG GIT_HTTP_USER_AGENT\n"
    "ENV GIT_HTTP_USER_AGENT=${GIT_HTTP_USER_AGENT}\n"
)
_FROM_LINE = re.compile(r"^([ \t]*FROM[^\n]*)(?:\n|\Z)", re.IGNORECASE | re.MULTILINE)

class BuildError(RuntimeError):
    """Raised when an image cannot be built or verified."""


def _resolved_image(spec: ImageSpec, digest: str) -> ResolvedImage:
    return ResolvedImage(
        image_id=spec.image_id,
        target=spec.target,
        kind="container",
        ref=f"{spec.repository}@{digest}",
    )


def _image_outcome(
    spec: ImageSpec,
    image: ResolvedImage,
    *,
    built: bool,
    elapsed_seconds: int = 0,
    alias: str = "",
) -> ImageBuildResult:
    return ImageBuildResult(image=image, content_hash=spec.content_hash,
                            built=built, elapsed_seconds=elapsed_seconds,
                            alias=alias)


def resolved_image_for_content_tag(
    spec: ImageSpec,
    content_tag: str,
) -> ResolvedImage:
    """Resolve one content tag to an immutable image."""
    registry = Registry(spec.repository)
    manifest = registry.require_manifest(content_tag)
    return _resolved_image(spec, manifest.digest)


def check_build_environment() -> None:
    """Check whether the Docker build environment is usable."""
    if not shutil.which("docker"):
        raise BuildError("docker is not available")
    version = subprocess.run(
        ["docker", "version", "--format", "client={{.Client.Version}}"],
        capture_output=True, text=True, check=False,
    )
    if version.returncode != 0:
        raise BuildError((version.stderr or version.stdout).strip() or "docker is not usable")
    buildx = subprocess.run(
        ["docker", "buildx", "version"],
        capture_output=True, text=True, check=False,
    )
    if buildx.returncode != 0:
        raise BuildError("docker buildx is not available")


def _memory_gb() -> int:
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return 0
    match = re.search(r"^MemTotal:\s+(\d+) kB$", text, re.MULTILINE)
    return int(match.group(1)) // 1048576 if match else 0


def max_jobs(
    spec: str = "auto",
    *,
    cores: int | None = None,
    mem_gb: int | None = None,
) -> int:
    if spec and spec != "auto":
        try:
            return max(1, int(spec))
        except ValueError as exc:
            raise BuildError(f"invalid max jobs value: {spec!r}") from exc
    cores = cores if cores is not None else (os.cpu_count() or 2)
    mem_gb = mem_gb if mem_gb is not None else _memory_gb()
    return max(1, min(cores, max(1, mem_gb // 3)))


def build_command(
    spec: ImageSpec,
    *,
    use_cache: bool,
    jobs: int = 1,
    dockerfile: Path | None = None,
) -> list[str]:
    cache_args: list[str] = []
    if use_cache:
        scope = f"torchturbo-{spec.alias}"
        cache_args = [f"--cache-from=type=gha,scope={scope}",
                      f"--cache-to=type=gha,mode=min,scope={scope}"]
    build_args = [f"--build-arg={key}={value}"
                  for key, value in sorted(spec.ci_build_args.items())]
    return [
        "docker", "buildx", "build",
        "--progress=plain", f"--platform={spec.platform}",
        f"--file={dockerfile or spec.dockerfile}",
        f"--build-arg=MAX_JOBS={jobs}", *build_args,
        "--provenance=false", "--sbom=false", *cache_args,
        "--tag", spec.content_ref,
        "--output=type=image,push=true,oci-mediatypes=false", spec.context,
    ]


# Compiling the FLA library requires cloning its GitCode repository, but GitCode
# rejects requests from the git version bundled in the CANN base image. Patch
# only the build Dockerfile so the image content identity stays unchanged.
def patch_dockerfile(spec: ImageSpec, root: Path) -> tuple[Path, Path | None]:
    """Patch the build Dockerfile with a GitCode-compatible user agent."""
    original = root / spec.dockerfile
    source = original.read_text(encoding="utf-8")
    user_agent = spec.ci_build_args.get("GIT_HTTP_USER_AGENT", "")
    if not user_agent or "GIT_HTTP_USER_AGENT" in source:
        return original, None
    patched, count = _FROM_LINE.subn(rf"\1\n{_GIT_USER_AGENT_PATCH}", source)
    if not count:
        raise BuildError(f"dockerfile has no FROM instruction: {spec.dockerfile}")
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", prefix="torchturbo-ci-Dockerfile-",
        suffix=".tmp", delete=False,
    ) as handle:
        handle.write(patched)
        temporary = Path(handle.name)
    return temporary, temporary


def _run_build(command: list[str], *, cwd: Path) -> int:
    process = subprocess.Popen(
        command, cwd=str(cwd), text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, bufsize=1,
    )
    if process.stdout is None:  # pragma: no cover - Popen requested a pipe
        raise BuildError("failed to capture docker buildx output")
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def build_image(
    spec: ImageSpec,
    root: Path,
    *,
    use_cache: bool = True,
    jobs: int = 1,
) -> int:
    dockerfile, temporary = patch_dockerfile(spec, root)
    try:
        command = build_command(
            spec, use_cache=use_cache, jobs=jobs, dockerfile=dockerfile
        )
        started = time.monotonic()
        returncode = _run_build(command, cwd=root)
        elapsed = int(time.monotonic() - started)
        if returncode != 0:
            raise BuildError(
                f"image build failed (exit {returncode}); "
                "see the docker output above"
            )
        return elapsed
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def get_or_build_image(
    spec: ImageSpec,
    root: Path,
    *,
    force: bool = False,
    jobs: str = "auto",
) -> ImageBuildResult:
    """Return an immutable content image, building it only when it is absent."""
    registry = Registry(spec.repository)
    if not force:
        manifest = registry.find_manifest(spec.content_tag)
        if manifest is not None:
            return _image_outcome(
                spec, _resolved_image(spec, manifest.digest), built=False
            )

    check_build_environment()
    elapsed = build_image(spec, root, use_cache=not force, jobs=max_jobs(jobs))
    manifest = registry.require_manifest(spec.content_tag)
    image = _resolved_image(spec, manifest.digest)
    return _image_outcome(spec, image, built=True, elapsed_seconds=elapsed)


def resolve_image(spec: ImageSpec) -> ResolvedImage:
    """Resolve one logical image to an immutable image."""
    try:
        return resolved_image_for_content_tag(spec, spec.content_tag)
    except RegistryError as exc:
        raise RegistryError(
            f"{exc}; if the content tag was never built, run the Image Pipeline "
            "workflow (workflow_dispatch) to build it"
        ) from exc


def promote_image(spec: ImageSpec, digest: str) -> ImageBuildResult:
    """Point the stable publish alias at one tested image digest."""
    registry = Registry(spec.repository)
    registry.promote_to_alias(spec.alias, digest)
    promoted = registry.require_manifest(spec.alias)
    if promoted.digest != digest:
        raise RegistryError(
            f"promote verification failed: {spec.alias}={promoted.digest}, "
            f"expected {digest}"
        )
    return _image_outcome(
        spec, _resolved_image(spec, digest), built=False, alias=spec.alias
    )
