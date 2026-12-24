"""CLI entry point for running TorchTurbo integration test suites."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path_entry in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _path_entry not in sys.path:
        sys.path.insert(0, _path_entry)

from tests.integration_tests.suites import get_test_suite, list_suite_names  # noqa: E402
from tests.integration_tests.workflow import IntegrationTestWorkflow  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for selecting and running a test suite."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end TorchTurbo integration test suites."
    )
    parser.add_argument(
        "--suite",
        required=True,
        choices=list_suite_names(),
        help="Name of the registered TestSuite to run.",
    )
    parser.add_argument(
        "--platform",
        default=None,
        choices=("cpu", "npu"),
        help="Only run the cases targeting this platform; omit to run every case in the suite.",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional case path; omit to run all matching cases.",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Use the caller's prepared environment instead of installing dependencies.",
    )
    parser.add_argument(
        "--no-save-checkpoint",
        action="store_true",
        help="Disable final checkpoint saving for CI runs.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Resolved local model directory overriding TRAIN_ARGS.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Resolved local dataset path overriding TRAIN_ARGS.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load the requested ``TestSuite`` and execute it through ``IntegrationTestWorkflow``."""
    args = parse_args(argv)
    suite = get_test_suite(args.suite)
    workflow = IntegrationTestWorkflow(
        skip_install=args.skip_install,
        no_save_checkpoint=args.no_save_checkpoint,
        model_path=args.model_path,
        dataset_path=args.dataset_path,
    )
    workflow.run_suite(
        suite=suite,
        platform=args.platform,
        path=args.path,
    )


if __name__ == "__main__":
    main()
