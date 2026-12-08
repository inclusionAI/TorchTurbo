#!/usr/bin/env python3
"""Structured model and reader for ci_config.yml."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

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
from ...contracts.image_contract import IMAGE_KINDS
from ...image.image_config import RuntimeImage


class CiConfigError(DiagnosticError):
    """Raised when CI configuration is invalid."""


def _diagnostic(path: str, message: str) -> Diagnostic:
    return Diagnostic(
        code="invalid-ci-config",
        location=path,
        message=message,
    )


@dataclass(frozen=True)
class ImageConfig:
    kind: str
    ref: str = ""
    build: dict[str, Any] | None = None
    publish: dict[str, Any] | None = None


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
class OverrideConfig:
    venv: str | None = None
    timeout_minutes: int | None = None


@dataclass(frozen=True)
class PytestConfig:
    timeout_minutes: dict[str, int]
    overrides: dict[str, OverrideConfig] = field(default_factory=dict)


@dataclass(frozen=True)
class IntegrationSuiteConfig:
    timeout_minutes: dict[str, int]
    overrides: dict[str, OverrideConfig] = field(default_factory=dict)


@dataclass(frozen=True)
class TestsConfig:
    pytest: PytestConfig
    integration: dict[str, IntegrationSuiteConfig]


@dataclass(frozen=True)
class ProfileSelection:
    image: str
    pytest_dirs: list[str] | None = None
    integration_cases: list[str] | None = None


@dataclass(frozen=True)
class CiConfig:
    python: str
    platforms: dict[str, PlatformConfig]
    venvs: dict[str, VenvConfig]
    tests: TestsConfig
    profiles: dict[str, list[ProfileSelection]]
    runtime_images: dict[str, RuntimeImage] = field(
        default_factory=dict,
        metadata={"omegaconf_ignore": True},
    )


class ConfigReader:
    """Read ci_config.yml, derive runtime views, and collect diagnostics."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.issues: list[Diagnostic] = []

    def _parse(self) -> CiConfig:
        try:
            raw = OmegaConf.load(self.root / CI_CONFIG_PATH)
            merged = OmegaConf.merge(OmegaConf.structured(CiConfig), raw)
            return OmegaConf.to_object(merged)
        except (OSError, ValueError, YAMLError, OmegaConfBaseException) as exc:
            message = str(exc).splitlines()[0] or type(exc).__name__
            raise CiConfigError([_diagnostic(
                self._error_location(exc),
                message,
            )]) from exc

    def read(self) -> CiConfig:
        config = self._parse()
        runtime_images = self._runtime_images(config)
        self._validate(config, runtime_images)
        if self.issues:
            raise CiConfigError(self.issues)
        return replace(config, runtime_images=runtime_images)


    def _runtime_images(
        self,
        config: CiConfig,
    ) -> dict[str, RuntimeImage]:
        images: dict[str, RuntimeImage] = {}
        for target, platform in config.platforms.items():
            for variant, image in platform.images.items():
                image_id = f"{target}-{variant}"
                path = f"platforms.{target}.images.{variant}"
                self._check(image_id not in images, path, "duplicate image ID")
                self._check(image.kind in IMAGE_KINDS, f"{path}.kind", f"must be one of {sorted(IMAGE_KINDS)}")

                if image.kind == "container":
                    self._check(
                        image.build is not None and image.publish is not None,
                        path,
                        "container image requires build and publish settings",
                    )

                images[image_id] = RuntimeImage(
                    image_id=image_id,
                    target=target,
                    kind=image.kind,
                    ref=image.ref,
                )
        return images

    def _validate(
        self,
        config: CiConfig,
        runtime_images: dict[str, RuntimeImage],
    ) -> None:
        self._check(bool(config.python.strip()), "python", "must not be empty")
        self._check("default" in config.venvs, "venvs",
                    "default venv is required")
        for name, venv in config.venvs.items():
            for requirement in venv.requirements:
                self._check(
                    (self.root / requirement).is_file(),
                    f"venvs.{name}.requirements",
                    f"missing file {requirement!r}",
                )

        for target, platform in config.platforms.items():
            self._validate_platform(target, platform)

        pytest = config.tests.pytest
        self._validate_devices(
            pytest.timeout_minutes,
            "tests.pytest.timeout_minutes",
        )
        self._validate_overrides(
            pytest.overrides,
            "tests.pytest.overrides",
            config,
        )

        for name, suite in config.tests.integration.items():
            path = f"tests.integration.{name}"
            self._validate_devices(suite.timeout_minutes, f"{path}.timeout_minutes")
            self._validate_overrides(suite.overrides, f"{path}.overrides", config)

        self._validate_profiles(config, runtime_images)

    def _validate_platform(
        self,
        target: str,
        platform: PlatformConfig,
    ) -> None:
        path = f"platforms.{target}"
        runner = platform.runner
        capacities = runner.capacities
        self._check(bool(target.strip()), path, "target name must not be empty")
        self._check(platform.device in DEVICES, f"{path}.device",
                    f"unknown device {platform.device!r}")
        self._check(bool(platform.images), f"{path}.images",
                    "must not be empty")
        self._check(
            bool(capacities) and all(capacity >= 1 for capacity in capacities),
            f"{path}.runner.capacities",
            "must contain capacities >= 1",
        )
        self._check(
            len(capacities) == len(set(capacities)),
            f"{path}.runner.capacities",
            "must not contain duplicate values",
        )
        self._check(
            bool(runner.label) != bool(runner.label_prefix),
            f"{path}.runner",
            "set exactly one of label or label_prefix",
        )
        if runner.label:
            self._check(
                len(set(capacities)) == 1,
                f"{path}.runner.label",
                "requires exactly one capacity",
            )
        for variant in platform.images:
            self._check(bool(variant.strip()), f"{path}.images.{variant}",
                        "variant name must not be empty")

    def _validate_devices(self, timeouts: dict[str, int], path: str) -> None:
        for device in timeouts:
            self._check(device in DEVICES, f"{path}.{device}", "unknown device")

    def _validate_overrides(
        self,
        overrides: dict[str, OverrideConfig],
        path: str,
        config: CiConfig,
    ) -> None:
        for name, override in overrides.items():
            if override.venv is not None:
                self._check(
                    override.venv in config.venvs,
                    f"{path}.{name}.venv",
                    f"unknown venv {override.venv!r}",
                )

    def _validate_profiles(
        self,
        config: CiConfig,
        runtime_images: dict[str, RuntimeImage],
    ) -> None:
        for name in PROFILE_NAMES:
            self._check(name in config.profiles, "profiles",
                        f"required profile {name!r} is missing")
        integration_suites = set(config.tests.integration)
        for profile_name, selections in config.profiles.items():
            path = f"profiles.{profile_name}"
            self._check(bool(selections), path,
                        "at least one selection is required")
            seen_images: set[str] = set()
            for index, selection in enumerate(selections):
                where = f"{path}[{index}]"
                self._check(selection.image in runtime_images, f"{where}.image",
                            f"unknown image {selection.image!r}")
                self._check(selection.image not in seen_images, where,
                            "duplicate image selection")
                seen_images.add(selection.image)
                self._validate_pytest_dirs(selection.pytest_dirs,
                                           f"{where}.pytest_dirs")
                self._validate_integration_cases(
                    selection.integration_cases,
                    f"{where}.integration_cases",
                    integration_suites,
                )

    def _validate_pytest_dirs(self, values: list[str] | None, path: str) -> None:
        self._validate_selection(values, path)
        for directory in values or ():
            if directory != "all":
                self._check(
                    bool(directory.strip()) and "/" not in directory,
                    path,
                    f"{directory!r} must be a top-level directory or 'all'",
                )

    def _validate_integration_cases(
        self,
        values: list[str] | None,
        path: str,
        suites: set[str],
    ) -> None:
        self._validate_selection(values, path)
        for case_id in values or ():
            if case_id == "all":
                continue
            suite, separator, case = case_id.partition("/")
            self._check(
                bool(separator and case and suite in suites),
                path,
                f"unknown integration case {case_id!r}",
            )

    def _validate_selection(
        self,
        values: list[str] | None,
        path: str,
    ) -> None:
        self._check(values is not None, path,
                    "must be explicit: use [all] or []")
        if values is None:
            return
        self._check("all" not in values or len(values) == 1, path,
                    "[all] cannot be combined with other values")
        self._check(len(values) == len(set(values)), path,
                    "must not contain duplicate values")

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


def bind_image_refs(config: CiConfig, refs: dict[str, str]) -> CiConfig:
    """Return a config whose runtime image refs are pinned."""
    issues = [
        _diagnostic(f"runtime_images.{name}", "no image definition")
        for name in sorted(set(refs) - set(config.runtime_images))
    ]
    runtime_images: dict[str, RuntimeImage] = {}
    for name, image in config.runtime_images.items():
        ref = refs.get(name) or image.ref
        if image.kind == "container" and "@sha256:" not in ref:
            issues.append(_diagnostic(
                f"runtime_images.{name}.ref",
                "must be digest-pinned",
            ))
        runtime_images[name] = replace(image, ref=ref)
    if issues:
        raise CiConfigError(issues)
    return replace(config, runtime_images=runtime_images)


def load_config(root: Path) -> CiConfig:
    """Load and validate ci_config.yml."""
    return ConfigReader(root).read()
