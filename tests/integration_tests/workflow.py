"""End-to-end integration test execution workflow."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tests.integration_tests.checkpoint_generator import (
    INDEX_FILENAME,
    CheckpointGenerator,
)
from tests.integration_tests.metrics_comparer import MetricsComparer

if TYPE_CHECKING:
    from tests.integration_tests.suites import TestCase, TestSuite

INTEGRATION_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CaseConfig:
    """Model, training, engine, launch, and environment options parsed from ``config.yaml``."""

    model_args: dict[str, Any]
    train_args: dict[str, Any]
    engine_config: dict[str, Any]
    launch_args: dict[str, Any]
    env_vars: dict[str, Any]
    update_golden: bool

    @classmethod
    def from_yaml(cls, path: Path) -> CaseConfig:
        """Load and validate a test case YAML configuration file."""
        import yaml

        dict_keys = (
            "MODEL_ARGS",
            "TRAIN_ARGS",
            "ENGINE_CONFIG",
            "LAUNCH_ARGS",
            "ENV_VARS",
        )
        expected_keys = {*dict_keys, "UPDATE_GOLDEN"}

        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise TypeError(f"{path} must contain a YAML mapping")

        missing = sorted(expected_keys - set(document))
        extra = sorted(set(document) - expected_keys)
        if missing or extra:
            raise ValueError(f"{path}: missing={missing}, unexpected={extra}")

        for key in dict_keys:
            if not isinstance(document[key], dict):
                raise TypeError(f"{path}: {key} must be a mapping")
        if not isinstance(document["UPDATE_GOLDEN"], bool):
            raise TypeError(f"{path}: UPDATE_GOLDEN must be a boolean")

        return cls(
            model_args=dict(document["MODEL_ARGS"]),
            train_args=dict(document["TRAIN_ARGS"]),
            engine_config=dict(document["ENGINE_CONFIG"]),
            launch_args=dict(document["LAUNCH_ARGS"]),
            env_vars=dict(document["ENV_VARS"]),
            update_golden=document["UPDATE_GOLDEN"],
        )

    def to_snapshot(self, case: TestCase) -> dict[str, Any]:
        """Serialize the combined YAML configuration and ``TestCase`` metadata."""
        return {
            "UPDATE_GOLDEN": self.update_golden,
            "MODEL_ARGS": self.model_args,
            "TRAIN_ARGS": self.train_args,
            "ENGINE_CONFIG": self.engine_config,
            "LAUNCH_ARGS": self.launch_args,
            "ENV_VARS": self.env_vars,
            "PATH": case.path,
            "FRAMEWORK": case.framework,
            "MODE": case.mode,
            "TEST_TYPE": case.test_type,
            "COMPARE": case.compare,
            "METRICS": case.metrics.to_dict() if case.metrics is not None else {},
        }


class IntegrationTestWorkflow:
    """Execute end-to-end integration test suites from asset setup to metric verification."""

    def __init__(
        self,
        checkpoint_generator: CheckpointGenerator | None = None,
        metrics_comparer: MetricsComparer | None = None,
        *,
        skip_install: bool = False,
        no_save_checkpoint: bool = False,
        model_path: Path | None = None,
        dataset_path: Path | None = None,
    ) -> None:
        self.checkpoint_generator = checkpoint_generator or CheckpointGenerator()
        self.metrics_comparer = metrics_comparer or MetricsComparer()
        self.repo_root = INTEGRATION_ROOT.parents[1]
        self.skip_install = skip_install
        self.no_save_checkpoint = no_save_checkpoint
        self.model_path = model_path
        self.dataset_path = dataset_path

    def run_suite(
        self,
        suite: TestSuite,
        platform: str | None,
        path: str | None = None,
    ) -> list[Path]:
        """Run the cases in ``suite`` for ``platform``; ``None`` runs every case.

        Args:
            suite: Test suite instance to run.
            platform: Target hardware platform (``"cpu"`` or ``"npu"``), or ``None``
                to skip platform filtering and run every case in the suite.
            path: Optional case path within ``suite``; ``None`` runs every match.

        Returns:
            List of run directories generated for the executed cases.
        """
        selected_cases = suite.select_cases(platform=platform, path=path)
        scope = platform if platform is not None else "all"
        print(
            f"Running suite {suite.name!r} ({len(selected_cases)} case(s), platform={scope})",
            flush=True,
        )
        return [self.run_case(case) for case in selected_cases]

    def run_case(self, case: TestCase) -> Path:
        """Execute a single ``TestCase`` in an isolated output directory."""
        import yaml

        print(f"\n===== {case.path} =====", flush=True)
        case_dir = INTEGRATION_ROOT / "cases" / case.path
        config_path = case_dir / "config.yaml"
        golden_path = case_dir / f"golden_values_{case.platform}.json"

        config = self._load_case_config(case, config_path)
        model_key = "model" if case.framework == "swift" else "model_name_or_path"

        self._validate_case_inputs(case, config, model_key, config_path, golden_path)

        # skip_install = True: Use the CICD-provided environment.
        if self.skip_install:
            print("Use dependencies prepared by CICD", flush=True)
        else:
            self._install_dependencies(case)

        snapshot = config.to_snapshot(case)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_dir = INTEGRATION_ROOT / "outputs" / case.path / timestamp
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(snapshot, sort_keys=False),
            encoding="utf-8",
        )
        engine_config_path = run_dir / "tt_config.yaml"
        engine_config_path.write_text(
            yaml.safe_dump({"engine_config": config.engine_config}, sort_keys=False),
            encoding="utf-8",
        )

        model_path = self._prepare_model(
            case, config, model_key, run_dir, engine_config_path
        )

        train_args = dict(config.train_args)
        train_args.pop("tokenizer", None)
        train_args.update(
            {
                "tt_config": str(engine_config_path),
                "output_dir": str(run_dir / "training"),
                "logging_dir": str(run_dir / "tensorboard"),
            }
        )

        subprocess_env = os.environ.copy()
        subprocess_env.update(
            {
                key: str(value).lower() if isinstance(value, bool) else str(value)
                for key, value in config.env_vars.items()
            }
        )
        subprocess_env["TENSORBOARD_LOGGING_DIR"] = str(run_dir / "tensorboard")

        if case.framework == "swift":
            self._run_swift(
                train_args, model_path, config.launch_args, subprocess_env, run_dir
            )
        elif case.framework == "llamafactory":
            self._run_llamafactory(
                train_args, model_path, config.launch_args, subprocess_env, run_dir
            )
        else:
            raise NotImplementedError(f"Unsupported framework: {case.framework!r}")

        if case.compare or config.update_golden:
            if case.metrics is None:
                raise ValueError(
                    f"Case {case.path!r} requires Metrics to compare or update golden"
                )
            self.metrics_comparer.compare_run(
                run_dir=run_dir,
                golden_path=golden_path,
                metrics=case.metrics,
                update_golden=config.update_golden,
                case_snapshot=snapshot,
            )

        return run_dir

    def _load_case_config(self, case: TestCase, config_path: Path) -> CaseConfig:
        config = CaseConfig.from_yaml(config_path)
        model_key = "model" if case.framework == "swift" else "model_name_or_path"
        dataset_key = "dataset" if case.framework == "swift" else "dataset_dir"
        train_args = dict(config.train_args)

        for key, override in (
            (model_key, self.model_path),
            (dataset_key, self.dataset_path),
        ):
            if override is not None:
                train_args[key] = str(override)
            elif key in train_args:
                train_args[key] = self._local_asset_value(
                    train_args[key], field=f"{case.path}.{key}"
                )

        if self.no_save_checkpoint:
            train_args["save_strategy"] = "no"

        return replace(config, train_args=train_args)

    def _local_asset_value(self, value: Any, *, field: str) -> Any:
        if isinstance(value, dict):
            candidates = [value]
        elif isinstance(value, list) and all(isinstance(item, dict) for item in value):
            candidates = value
        else:
            return value

        for candidate in candidates:
            raw_path = candidate.get("path")
            if (
                str(candidate.get("source", "")).lower() == "local"
                and isinstance(raw_path, str)
                and raw_path
            ):
                path = Path(raw_path).expanduser()
                if not path.is_absolute():
                    path = INTEGRATION_ROOT / path
                if path.exists():
                    return str(path.absolute())

        raise ValueError(
            f"{field}: no local source is available; "
            "pass a resolved --model-path or --dataset-path"
        )

    def _resolve_path(self, value: str | Path) -> Path:
        """Resolve an asset path without replacing a named symlink with its blob."""
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = INTEGRATION_ROOT / path
        if not path.exists():
            raise FileNotFoundError(path)
        return path.absolute()

    def _validate_case_inputs(
        self,
        case: TestCase,
        config: CaseConfig,
        model_key: str,
        config_path: Path,
        golden_path: Path,
    ) -> None:
        """Validate training inputs, checkpoint generation requirements, and golden files."""
        train_args = config.train_args
        if not train_args.get("dataset"):
            raise ValueError(f"{config_path}: TRAIN_ARGS.dataset is required")

        configured_model = train_args.get(model_key)
        if case.test_type == "frozen-start" and not configured_model:
            raise ValueError(
                f"{config_path}: test_type='frozen-start' requires TRAIN_ARGS.{model_key}"
            )
        if not configured_model:
            if not train_args.get("tokenizer"):
                raise ValueError(
                    f"{config_path}: TRAIN_ARGS.tokenizer is required when model path is unset"
                )
            if train_args.get("seed") is None:
                raise ValueError(
                    f"{config_path}: TRAIN_ARGS.seed is required when model path is unset"
                )

        if case.compare and not config.update_golden and not golden_path.is_file():
            raise FileNotFoundError(
                f"Golden file {golden_path} not found; set UPDATE_GOLDEN: true to create one"
            )

    def _install_dependencies(self, case: TestCase) -> None:
        """Run framework dependency installer scripts on accelerator platforms."""
        if case.platform == "cpu":
            print(
                "Skip dependency install on cpu: using active Python environment",
                flush=True,
            )
            return

        model_dir = Path(case.path).parts[0]
        script_name = (
            "install_swift_deps.sh"
            if case.framework == "swift"
            else "install_lf_deps.sh"
        )
        script_path = self.repo_root / "scripts" / "runs" / model_dir / script_name
        print(f"Installing dependencies: {script_path}", flush=True)
        subprocess.run(
            ["bash", str(script_path)],
            cwd=self.repo_root,
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def _prepare_model(
        self,
        case: TestCase,
        config: CaseConfig,
        model_key: str,
        run_dir: Path,
        engine_config_path: Path,
    ) -> Path:
        """Validate an existing checkpoint directory or generate a fresh CPU checkpoint."""
        from transformers import AutoTokenizer

        configured_model = config.train_args.get(model_key)
        if configured_model:
            model_path = self._resolve_path(configured_model)
            for required_file in ("config.json", INDEX_FILENAME):
                if not (model_path / required_file).is_file():
                    raise ValueError(
                        f"Existing checkpoint is missing required file: {model_path / required_file}"
                    )
            AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=False,
            )
            return model_path

        tokenizer_dir = self._resolve_path(config.train_args["tokenizer"])
        return self.checkpoint_generator.generate(
            model_args=config.model_args,
            tokenizer_dir=tokenizer_dir,
            engine_config_path=engine_config_path,
            output_dir=run_dir / "initial_checkpoint",
            seed=int(config.train_args["seed"]),
        )

    def _run_swift(
        self,
        train_args: dict[str, Any],
        model_path: Path,
        launch_args: dict[str, Any],
        env: dict[str, str],
        run_dir: Path,
    ) -> None:
        """Resolve ms-swift dataset paths, configure PYTHONPATH, and launch SFT."""
        train_args["model"] = str(model_path)
        raw_datasets = (
            train_args["dataset"]
            if isinstance(train_args["dataset"], list)
            else [train_args["dataset"]]
        )
        train_args["dataset"] = [str(self._resolve_path(item)) for item in raw_datasets]

        pythonpath_entries = [str(self.repo_root / "src")]
        if env.get("SWIFT_SRC_DIR"):
            pythonpath_entries.append(env["SWIFT_SRC_DIR"])
        if env.get("PYTHONPATH"):
            pythonpath_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

        entry_args = [str(self.repo_root / "scripts" / "runs" / "run_swift.py"), "sft"]
        self._launch_distributed(entry_args, train_args, launch_args, env, run_dir)

    def _run_llamafactory(
        self,
        train_args: dict[str, Any],
        model_path: Path,
        launch_args: dict[str, Any],
        env: dict[str, str],
        run_dir: Path,
    ) -> None:
        """Resolve LLaMA-Factory dataset paths, configure PYTHONPATH, and launch training."""
        train_args.pop("model", None)
        train_args["model_name_or_path"] = str(model_path)
        if train_args.get("dataset_dir"):
            train_args["dataset_dir"] = str(self._resolve_path(train_args["dataset_dir"]))

        source_dir = env.get("TORCHTURBO_SRC_DIR") or str(self.repo_root / "src")
        pythonpath_entries = [source_dir, "/opt/MindSpeed"]
        if env.get("PYTHONPATH"):
            pythonpath_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)

        entry_args = [str(self.repo_root / "scripts" / "runs" / "run_lf.py")]
        self._launch_distributed(entry_args, train_args, launch_args, env, run_dir)

    def _launch_distributed(
        self,
        entry_args: list[str],
        train_args: dict[str, Any],
        launch_args: dict[str, Any],
        env: dict[str, str],
        run_dir: Path,
    ) -> None:
        """Launch distributed training via ``torch.distributed.run`` and log output."""

        def format_args(options: dict[str, Any]) -> list[str]:
            tokens: list[str] = []
            for name, value in options.items():
                if value is None:
                    continue
                tokens.append(f"--{name}")
                if isinstance(value, dict):
                    tokens.append(json.dumps(value))
                else:
                    items = value if isinstance(value, list) else [value]
                    tokens.extend(
                        str(item).lower() if isinstance(item, bool) else str(item)
                        for item in items
                    )
            return tokens

        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            *format_args(launch_args),
            *entry_args,
            *format_args(train_args),
        ]
        print(f"Run directory: {run_dir}\n{shlex.join(command)}", flush=True)

        log_path = run_dir / "training.log"
        with (
            log_path.open("w", encoding="utf-8") as log_file,
            subprocess.Popen(
                command,
                cwd=self.repo_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as process,
        ):
            assert process.stdout is not None
            for line in process.stdout:
                log_file.write(line)
                log_file.flush()
                print(line, end="", flush=True)
            returncode = process.wait()

        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, command)
