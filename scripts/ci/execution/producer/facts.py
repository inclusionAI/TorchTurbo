#!/usr/bin/env python3
"""Derive test facts from pytest markers and integration suite case catalogs."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ...contracts.base import Diagnostic, DiagnosticError

PYTEST_ROOT = Path("tests/unit_tests")
INTEGRATION_ROOT = Path("tests/integration_tests")
INTEGRATION_RUNNER_SCRIPT = (INTEGRATION_ROOT / "scripts/run_tests.py").as_posix()
INTEGRATION_SUITE_DIRECTORY = INTEGRATION_ROOT / "test_suite"
DEVICE_MARKERS = frozenset({"cpu", "npu", "gpu"})
MULTI_MARKERS = {"multi_npu": "npu", "multi_gpu": "gpu"}
REQUIRED_MARKERS = ("cpu", "npu", "multi_npu", "gpu", "multi_gpu", "integration")
RANK_PARAMETERS = frozenset({"world_size", "nprocs", "num_processes", "rank_size"})


class FactsError(DiagnosticError):
    """Raised when repository test facts are missing or inconsistent."""


@dataclass(frozen=True)
class PytestFact:
    path: str
    directory: str | None
    framework: str | None
    model_type: str | None
    ranks_by_device: Mapping[str, int]

    @property
    def devices(self) -> tuple[str, ...]:
        return tuple(sorted(self.ranks_by_device))


@dataclass(frozen=True)
class IntegrationFact:
    suite: str
    case_id: str
    model_type: str
    framework: str
    device: str
    ranks: int


@dataclass(frozen=True)
class CiFacts:
    pytest: tuple[PytestFact, ...]
    integration: tuple[IntegrationFact, ...]


def _issue(path: str, message: str, code: str = "invalid-test-facts") -> Diagnostic:
    return Diagnostic(code=code, location=path, message=message)


def _collect_pytest_path_metadata(
    path: str,
) -> tuple[str | None, str | None, str | None]:
    try:
        parts = Path(path).relative_to(PYTEST_ROOT).parts
    except ValueError:
        return None, None, None
    if len(parts) < 2:
        return None, None, None

    directory = parts[0]
    if directory == "adapters" and len(parts) >= 3:
        return directory, parts[1], None

    if directory == "models" and len(parts) >= 3:
        return directory, None, parts[1]

    return directory, None, None


def _marker_names(node: ast.AST) -> set[str]:
    values = node.elts if isinstance(node, (ast.List, ast.Tuple, ast.Set)) else [node]
    names: set[str] = set()
    for value in values:
        if isinstance(value, ast.Call):
            value = value.func
        if isinstance(value, ast.Attribute):
            names.add(value.attr)
    return names


def _collect_pytest_module_markers(module: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for node in module.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        if value is not None and any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in targets
        ):
            names |= _marker_names(value)
    return frozenset(names)


def _collect_pytest_functions(
    module: ast.Module,
) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [
        node for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test")
    ]


class _PytestRankVisitor(ast.NodeVisitor):
    """Collect the minimum rank required by one pytest function."""

    def __init__(self) -> None:
        self.rank = 1

    @classmethod
    def collect(cls, test: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
        visitor = cls()
        visitor.visit(test)
        return visitor.rank

    def visit_Call(self, node: ast.Call) -> None:
        name = self._call_name(node.func)
        if name == "parametrize" and len(node.args) >= 2:
            self.rank = max(self.rank, self._parametrized_rank(node))
        elif name == "require_npus":
            value = node.args[0] if node.args else None
            size = value.value if isinstance(value, ast.Constant) else None
            self.rank = max(self.rank, size if isinstance(size, int) else 2)
        elif name in {"spawn", "init_process_group"}:
            keyword = "world_size" if name == "init_process_group" else "nprocs"
            size = next(
                (
                    keyword_node.value.value
                    for keyword_node in node.keywords
                    if keyword_node.arg == keyword
                    and isinstance(keyword_node.value, ast.Constant)
                    and isinstance(keyword_node.value.value, int)
                ),
                None,
            )
            self.rank = max(self.rank, size if isinstance(size, int) else 2)
        self.generic_visit(node)

    @staticmethod
    def _call_name(func: ast.expr) -> str:
        if isinstance(func, ast.Attribute):
            return func.attr
        return func.id if isinstance(func, ast.Name) else ""

    @staticmethod
    def _parametrized_rank(call: ast.Call) -> int:
        try:
            parameters = ast.literal_eval(call.args[0])
            values = ast.literal_eval(call.args[1])
        except (ValueError, SyntaxError):
            return 1
        if isinstance(parameters, str):
            parameters = [part.strip() for part in parameters.split(",")]
        if not isinstance(parameters, (list, tuple)) or not isinstance(values, (list, tuple)):
            return 1
        indexes = [
            index for index, name in enumerate(parameters)
            if isinstance(name, str) and name in RANK_PARAMETERS
        ]
        required = 1
        for row in values:
            row = row if isinstance(row, (list, tuple)) else (row,)
            for index in indexes:
                if index < len(row) and isinstance(row[index], int):
                    required = max(required, row[index])
        return required


def _collect_pytest_device_ranks(
    tests: list[ast.FunctionDef | ast.AsyncFunctionDef],
    module: ast.Module,
) -> Mapping[str, int]:
    """Aggregate per-test rank requirements by device."""
    module_markers = _collect_pytest_module_markers(module)
    ranks: dict[str, int] = {}

    for test in tests:
        markers = set(module_markers)
        for decorator in test.decorator_list:
            markers |= _marker_names(decorator)
        multi = markers & MULTI_MARKERS.keys()
        devices = set(markers & DEVICE_MARKERS)
        devices.update(MULTI_MARKERS[name] for name in multi)
        devices = devices or {"cpu"}
        rank = max(_PytestRankVisitor.collect(test), 2 if multi else 1)
        for device in devices:
            ranks[device] = max(ranks.get(device, 1), rank)

    return {device: ranks[device] for device in sorted(ranks)}


def _collect_pytest_facts(root: Path) -> tuple[list[PytestFact], list[Diagnostic]]:
    facts: list[PytestFact] = []
    issues: list[Diagnostic] = []
    for path in sorted((root / PYTEST_ROOT).rglob("test_*.py")):
        relative_path = path.relative_to(root).as_posix()
        try:
            ast_tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, SyntaxError) as exc:
            issues.append(_issue(relative_path, f"cannot parse test file: {exc}"))
            continue

        test_functions = _collect_pytest_functions(ast_tree)
        if not test_functions:
            continue

        directory, framework, model_type = _collect_pytest_path_metadata(relative_path)
        facts.append(PytestFact(
            path=relative_path,
            directory=directory,
            framework=framework,
            model_type=model_type,
            ranks_by_device=_collect_pytest_device_ranks(test_functions, ast_tree),
        ))
    return facts, issues


def _load_integration_suite_cases(
    root: Path, suite_name: str
) -> tuple[list[Any] | None, Diagnostic | None]:
    """Execute the integration runner and return one suite's case catalog."""
    runner_path = INTEGRATION_RUNNER_SCRIPT

    def error(message: str) -> tuple[None, Diagnostic]:
        return None, _issue(
            runner_path,
            f"integration suite {suite_name!r} case catalog {message}",
            "integration-case-catalog",
        )

    try:
        process = subprocess.run(
            [
                sys.executable,
                str(root / runner_path),
                "--suite", suite_name,
                "--list-cases",
                "--json",
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        return error(f"cannot start: {exc}")
    if process.returncode:
        detail = (process.stderr or process.stdout).strip()
        return error(f"failed with rc={process.returncode}: {detail}")
    try:
        case_catalog = json.loads(process.stdout)
    except ValueError as exc:
        return error(f"is not JSON: {exc}")
    if not isinstance(case_catalog, dict):
        return error("must be a mapping")
    raw_cases = case_catalog.get("cases")
    if not isinstance(raw_cases, list):
        return error("cases must be a list")
    return raw_cases, None


def _build_integration_case_fact(
    root: Path,
    suite_name: str,
    raw_case: Any,
    index: int,
) -> tuple[IntegrationFact | None, list[Diagnostic]]:
    """Validate one catalog case and convert it into an IntegrationFact."""
    case_location = f"integration/{suite_name}/cases[{index}]"
    if not isinstance(raw_case, dict):
        return None, [_issue(case_location, "case must be a mapping")]

    case_id = raw_case.get("case_id")
    if not isinstance(case_id, str) or not case_id:
        return None, [_issue(
            f"{case_location}.case_id", "case_id is required"
        )]
    model_type = raw_case.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        return None, [_issue(
            f"{case_location}.model_type", "model_type is required"
        )]

    diagnostics: list[Diagnostic] = []
    ranks = raw_case.get("ranks")
    if not isinstance(ranks, int) or isinstance(ranks, bool) or ranks < 1:
        diagnostics.append(_issue(
            f"{case_location}.ranks", "ranks must be an integer >= 1"
        ))
        ranks = 1

    compares_results = raw_case.get("compare") is True
    if not compares_results:
        diagnostics.append(_issue(
            f"{case_location}.compare", "CI integration cases must compare"
        ))
    if raw_case.get("update_golden") is not False:
        diagnostics.append(_issue(
            f"{case_location}.update_golden",
            "CI must not update golden values",
        ))

    if compares_results:
        golden_path = raw_case.get("golden")
        if not isinstance(golden_path, str) or not (root / golden_path).is_file():
            diagnostics.append(_issue(
                f"{case_location}.golden", "golden file is missing"
            ))

    return IntegrationFact(
        suite=suite_name,
        case_id=case_id,
        model_type=model_type,
        framework=str(raw_case.get("framework") or ""),
        device=str(raw_case.get("device") or ""),
        ranks=ranks,
    ), diagnostics


def _collect_integration_facts(
    root: Path,
) -> tuple[list[IntegrationFact], list[Diagnostic]]:
    """Discover integration suites and load their case catalogs."""
    suite_paths = sorted(
        (root / INTEGRATION_SUITE_DIRECTORY).glob("*_suite.py")
    )
    facts: list[IntegrationFact] = []
    diagnostics: list[Diagnostic] = []
    for suite_path in suite_paths:
        suite_name = suite_path.stem
        raw_cases, catalog_diagnostic = _load_integration_suite_cases(
            root, suite_name
        )
        if catalog_diagnostic is not None:
            diagnostics.append(catalog_diagnostic)
            continue
        assert raw_cases is not None

        for index, raw_case in enumerate(raw_cases):
            case_fact, case_diagnostics = _build_integration_case_fact(
                root,
                suite_name,
                raw_case,
                index,
            )
            diagnostics.extend(case_diagnostics)
            if case_fact is not None:
                facts.append(case_fact)
    return facts, diagnostics


def load_facts(root: Path) -> CiFacts:
    """Load pytest and integration facts from repository content."""
    pytest, pytest_issues = _collect_pytest_facts(root)
    integration, integration_issues = _collect_integration_facts(root)
    issues = [*pytest_issues, *integration_issues]
    if not pytest:
        issues.append(_issue(PYTEST_ROOT.as_posix(), "no pytest facts found"))
    if issues:
        raise FactsError(issues)
    return CiFacts(
        pytest=tuple(pytest),
        integration=tuple(
            sorted(integration, key=lambda item: (item.suite, item.case_id))
        ),
    )
