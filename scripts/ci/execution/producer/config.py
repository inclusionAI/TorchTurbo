"""Structured model and reader for ci_config.yml."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

from ...contracts.base import (
    CI_CONFIG_PATH,
    DEVICES,
    PROFILE_NAMES,
    Diagnostic,
    DiagnosticError,
)
from ...image.image_config import (
    ImageConfig,
    ImageError,
    ImageSpec,
    RuntimeImage,
    build_image_spec,
)

FRAMEWORK_VENVS = {
    "llamafactory_v0": "llamafactory_v0",
    "llamafactory": "llamafactory_v0",
    "msswift": "msswift",
    "swift": "msswift",
}


def _diagnostic(path: str, message: str) -> Diagnostic:
    return Diagnostic(code="invalid-ci-config", location=path, message=message)


@dataclass(frozen=True)
class RunnerConfig:
    capacities: list[int]
    label: str | None = None
    label_prefix: str | None = None


@dataclass(frozen=True)
class PlatformConfig:
    device: str
    runner: RunnerConfig
    images: dict[str, ImageConfig]


@dataclass(frozen=True)
class VenvConfig:
    requirements: list[str] = field(default_factory=list)
    overrides: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PytestJobConfig:
    id: str
    venv: str
    ranks: int
    paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PytestConfig:
    timeout_minutes: int
    dirs: dict[str, list[PytestJobConfig]] = field(default_factory=dict)


@dataclass(frozen=True)
class IntegrationCaseConfig:
    suite: str
    case_id: str
    model_type: str
    framework: str
    device: str
    ranks: int

    @property
    def selector(self) -> str:
        return f"{self.suite}/{self.case_id}"


@dataclass(frozen=True)
class IntegrationConfig:
    timeout_minutes: dict[str, int]
    cases: list[IntegrationCaseConfig] = field(default_factory=list)


@dataclass(frozen=True)
class TestsConfig:
    pytest: PytestConfig
    integration: IntegrationConfig


@dataclass(frozen=True)
class ProfileSelection:
    image: str
    pytest_dirs: list[str] | None = None
    integration_cases: list[str] | None = None


@dataclass(frozen=True)
class CiConfig:
    platforms: dict[str, PlatformConfig]
    venvs: dict[str, VenvConfig]
    tests: TestsConfig
    profiles: dict[str, list[ProfileSelection]]
    runtime_images: dict[str, RuntimeImage] = field(
        default_factory=dict,
        metadata={"omegaconf_ignore": True},
    )
    image_specs: dict[str, ImageSpec] = field(
        default_factory=dict,
        metadata={"omegaconf_ignore": True},
    )


class ConfigReader:
    """Read ci_config.yml, derive runtime views, and collect diagnostics."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.issues: list[Diagnostic] = []

    def read(self) -> CiConfig:
        config = self._images(self._parse())
        self._validate(config)
        if self.issues:
            raise DiagnosticError(self.issues)
        return config

    def _parse(self) -> CiConfig:
        try:
            raw = OmegaConf.load(self.root / CI_CONFIG_PATH)
            merged = OmegaConf.merge(OmegaConf.structured(CiConfig), raw)
            return OmegaConf.to_object(merged)
        except (OSError, ValueError, YAMLError, OmegaConfBaseException) as exc:
            message = str(exc).splitlines()[0] or type(exc).__name__
            raise DiagnosticError([_diagnostic(self._error_location(exc), message)]) from exc

    def _images(self, config: CiConfig) -> CiConfig:
        runtime_images: dict[str, RuntimeImage] = {}
        image_specs: dict[str, ImageSpec] = {}
        dockerfiles: dict[str, str] = {}
        for target, platform in config.platforms.items():
            for image_id, image in platform.images.items():
                path = f"platforms.{target}.images.{image_id}"
                if image_id in runtime_images:
                    self.issues.append(_diagnostic(path, "duplicate image ID"))
                    continue
                if image.kind == "host":
                    runtime_images[image_id] = RuntimeImage(image_id, target, "host", image.ref)
                    continue
                try:
                    spec = build_image_spec(
                        self.root,
                        image_id=image_id,
                        target=target,
                        where=path,
                        image=image,
                    )
                except ImageError as exc:
                    self.issues.append(_diagnostic(path, str(exc)))
                    continue

                if spec.dockerfile in dockerfiles:
                    self.issues.append(
                        _diagnostic(
                            path,
                            f"dockerfile {spec.dockerfile!r} maps to both "
                            f"{dockerfiles[spec.dockerfile]!r} and {image_id!r}",
                        )
                    )
                    continue
                dockerfiles[spec.dockerfile] = image_id

                runtime_images[image_id] = RuntimeImage(image_id, target, "container", image.ref)
                image_specs[image_id] = spec
        return replace(config, runtime_images=runtime_images, image_specs=image_specs)

    def _validate(self, config: CiConfig) -> None:
        self._check("default" in config.venvs, "venvs", "default venv is required")
        for name, venv in config.venvs.items():
            for requirement in venv.requirements:
                self._check(
                    (self.root / requirement).is_file(),
                    f"venvs.{name}.requirements",
                    f"missing file {requirement!r}",
                )
        for target, platform in config.platforms.items():
            self._validate_platform(target, platform)
        self._validate_tests(config)
        self._validate_profiles(config)

    def _validate_platform(self, target: str, platform: PlatformConfig) -> None:
        path = f"platforms.{target}"
        runner = platform.runner
        capacities = runner.capacities
        runner_path = f"{path}.runner"
        capacities_path = f"{runner_path}.capacities"

        self._check(bool(target.strip()), path, "target name must not be empty")
        self._check(
            platform.device in DEVICES,
            f"{path}.device",
            f"unknown device {platform.device!r}",
        )
        self._check(bool(platform.images), f"{path}.images", "must not be empty")
        self._check(
            bool(capacities) and all(capacity >= 1 for capacity in capacities),
            capacities_path,
            "must contain capacities >= 1",
        )
        self._check(
            len(capacities) == len(set(capacities)),
            capacities_path,
            "must not contain duplicate values",
        )
        self._check(
            bool(runner.label) != bool(runner.label_prefix),
            runner_path,
            "set exactly one of label or label_prefix",
        )
        if runner.label:
            self._check(
                len(set(capacities)) == 1,
                f"{runner_path}.label",
                "requires exactly one capacity",
            )
        for image_id in platform.images:
            self._check(
                bool(image_id.strip()),
                f"{path}.images.{image_id}",
                "image ID must not be empty",
            )

    def _validate_tests(self, config: CiConfig) -> None:
        pytest_path = "tests.pytest"
        pytest = config.tests.pytest
        self._check(
            pytest.timeout_minutes >= 1,
            f"{pytest_path}.timeout_minutes",
            "must be >= 1",
        )
        seen_ids: set[str] = set()
        for directory, jobs in pytest.dirs.items():
            directory_path = f"{pytest_path}.dirs.{directory}"
            self._check(
                bool(directory.strip()) and "/" not in directory,
                directory_path,
                "must be a top-level directory",
            )
            for index, job in enumerate(jobs):
                where = f"{directory_path}[{index}]"
                self._check(bool(job.id.strip()), f"{where}.id", "must not be empty")
                self._check(job.id not in seen_ids, f"{where}.id", "duplicate pytest job ID")
                seen_ids.add(job.id)
                self._check(
                    job.venv in config.venvs,
                    f"{where}.venv",
                    f"unknown venv {job.venv!r}",
                )
                self._check(job.ranks >= 1, f"{where}.ranks", "must be >= 1")
                self._check(
                    bool(job.paths) and all(item.strip() for item in job.paths),
                    f"{where}.paths",
                    "must not be empty",
                )
                self._check(
                    len(job.paths) == len(set(job.paths)),
                    f"{where}.paths",
                    "must not contain duplicate values",
                )
                for path in job.paths:
                    self._check(
                        (self.root / path).is_dir(),
                        f"{where}.paths",
                        f"directory {path!r} does not exist",
                    )

        seen_cases: set[str] = set()
        for index, case in enumerate(config.tests.integration.cases):
            where = f"tests.integration.cases[{index}]"
            self._check(
                all(value.strip() for value in (case.suite, case.case_id, case.model_type, case.framework)),
                where,
                "case fields must not be empty",
            )
            self._check(case.selector not in seen_cases, where, f"duplicate integration case {case.selector!r}")
            seen_cases.add(case.selector)
            self._check(
                case.device in DEVICES,
                f"{where}.device",
                f"unknown device {case.device!r}",
            )
            self._check(case.ranks >= 1, f"{where}.ranks", "must be >= 1")

    def _validate_profiles(self, config: CiConfig) -> None:
        known_cases = {case.selector for case in config.tests.integration.cases}
        for name in PROFILE_NAMES:
            self._check(name in config.profiles, "profiles", f"missing {name!r}")

        for profile_name, selections in config.profiles.items():
            path = f"profiles.{profile_name}"
            self._check(bool(selections), path, "at least one selection is required")
            seen_images: set[str] = set()
            for index, selection in enumerate(selections):
                where = f"{path}[{index}]"
                self._check(
                    selection.image in config.runtime_images,
                    f"{where}.image",
                    f"unknown image {selection.image!r}",
                )
                self._check(
                    selection.image not in seen_images,
                    where,
                    "duplicate image selection",
                )
                seen_images.add(selection.image)
                self._validate_selection(selection.pytest_dirs, f"{where}.pytest_dirs")
                for directory in selection.pytest_dirs or ():
                    self._check(
                        directory == "all" or directory in config.tests.pytest.dirs,
                        f"{where}.pytest_dirs",
                        f"unknown pytest directory {directory!r}",
                    )
                self._validate_selection(selection.integration_cases, f"{where}.integration_cases")
                for case_id in selection.integration_cases or ():
                    self._check(
                        case_id == "all" or case_id in known_cases,
                        f"{where}.integration_cases",
                        f"unknown integration case {case_id!r}",
                    )

    def _validate_selection(self, values: list[str] | None, path: str) -> None:
        if values is None:
            return
        self._check(
            "all" not in values or len(values) == 1,
            path,
            "[all] cannot be combined with other values",
        )
        self._check(len(values) == len(set(values)), path, "must not contain duplicate values")

    def _check(self, condition: bool, path: str, message: str) -> None:
        if not condition:
            self.issues.append(_diagnostic(path, message))

    @staticmethod
    def _error_location(exc: Exception) -> str:
        key = getattr(exc, "full_key", None)
        if key:
            return str(key)
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            return f"{CI_CONFIG_PATH.as_posix()}:{mark.line + 1}"
        return CI_CONFIG_PATH.as_posix()


def bind_image_refs(
    config: CiConfig,
    refs: dict[str, str],
    required_ids: set[str] | None = None,
) -> CiConfig:
    """Return a config whose runtime image refs are pinned."""
    required = set(config.runtime_images) if required_ids is None else required_ids
    issues = [
        _diagnostic(f"runtime_images.{name}", "no image definition")
        for name in sorted(set(refs) - set(config.runtime_images))
    ]
    runtime_images: dict[str, RuntimeImage] = {}
    for name, image in config.runtime_images.items():
        ref = refs.get(name) or image.ref
        if name in required and image.kind == "container" and "@sha256:" not in ref:
            issues.append(_diagnostic(f"runtime_images.{name}.ref", "must be digest-pinned"))
        runtime_images[name] = replace(image, ref=ref)
    if issues:
        raise DiagnosticError(issues)
    return replace(config, runtime_images=runtime_images)


def load_config(root: Path) -> CiConfig:
    """Load and validate ci_config.yml."""
    return ConfigReader(root).read()
