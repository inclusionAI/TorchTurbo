"""Base contracts shared by the CI production and consumption domains."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
CI_CONFIG_PATH = Path("scripts/cicd/config/ci_config.yml")
DEVICES = ("cpu", "npu", "gpu")
PROFILE_NAMES = ("pull_request", "nightly")


class ContractError(ValueError):
    """Raised when a CI contract is malformed or internally inconsistent."""


def fail_contract(path: str, message: str) -> None:
    raise ContractError(f"{path} {message}")


class Contract:
    """Dataclass mixin that keeps the public ``to_dict`` API."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Diagnostic(Contract):
    code: str       # Machine-readable error code
    location: str   # File path or configuration field path
    message: str    # Human-readable explanation


class DiagnosticError(ValueError):
    """Raised when a CI step reports one or more structured diagnostics."""

    def __init__(self, issues: Iterable[Diagnostic]) -> None:
        self.issues = tuple(issues)
        super().__init__("; ".join(issue.message for issue in self.issues))
