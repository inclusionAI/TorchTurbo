"""Offline checks for the CUDA SFT report reducer."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


METRICS = Path(__file__).resolve().parents[2] / "scripts/runs/bailing_v3/benchmark_cuda_metrics.py"


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
def test_native256_switches_config_per_arm(tmp_path):
    driver = METRICS.with_name("benchmark_cuda.sh")
    (tmp_path / driver.name).write_bytes(driver.read_bytes().replace(b"\r\n", b"\n"))
    (tmp_path / "swift_sft_cuda.sh").write_bytes(
        b'echo "$TT_CONFIG $LOSS_CHUNK_SIZE $OMP_NUM_THREADS $MKL_NUM_THREADS"\n'
    )
    env = dict(os.environ, RESULTS="runs", MODEL="model", PYTHON="true",
               PEAK_BF16_TFLOPS="165.2", TT_CONFIG="base", NATIVE_CONFIG="native")
    result = subprocess.run(
        [shutil.which("bash"), driver.name, "native256"], cwd=tmp_path, env=env,
        check=True, capture_output=True, text=True,
    )
    base, candidate = "base 1024 4 4", "native 256 4 4"
    assert result.stdout.splitlines() == [base, candidate, candidate, base, base, candidate]


def make_run(directory: Path, allocated: int, delay: float = 1.0) -> Path:
    directory.mkdir()
    for rank in range(2):
        report = {
            "rank": rank,
            "input_sha256": str(rank + 1) * 64,
            "initial_memory": {"allocated_bytes": 5000, "reserved_bytes": 6000},
            "window_memory": {"allocated_bytes": allocated - rank, "reserved_bytes": 2000 + rank},
            "steps": [
                {"step": step, "seconds": delay * (1 + (step + rank) % 2), "segments": [4, rank + 1]}
                for step in range(21, 71)
            ],
        }
        (directory / f"rank-{rank}.json").write_text(json.dumps(report))
    return directory


def run_metrics(*args: object, success: bool = True) -> dict | str:
    result = subprocess.run(
        [sys.executable, str(METRICS), "--world-size", "2", *map(str, args)],
        capture_output=True, text=True, check=False,
    )
    if success:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode != 0
    return result.stderr


def test_slowest_rank_per_step_and_packed_tokens(tmp_path):
    result = run_metrics(make_run(tmp_path / "run", 1000))
    assert result["effective_tokens_per_second"] == 5.5
    assert result["median_step_seconds"] == 2
    assert result["peak_allocated_bytes"] == 1000
    assert result["peak_reserved_bytes"] == 2001


def test_compare_repeats(tmp_path):
    base = [make_run(tmp_path / f"base-{i}", 1000) for i in range(3)]
    runs = [make_run(tmp_path / f"run-{i}", size) for i, size in enumerate([800, 850, 999])]
    args = ["--baseline", *base, "--candidate", *runs]
    result = run_metrics(*args)
    assert result["allocated_reduction_fraction"] == pytest.approx(0.15)
    assert result["meets_memory_and_throughput_targets"]
    slow = [make_run(tmp_path / f"slow-{i}", 800, delay=1.1) for i in range(3)]
    assert not run_metrics("--baseline", *base, "--candidate", *slow)["meets_memory_and_throughput_targets"]
    assert "distinct" in run_metrics(*args[:-1], base[0], success=False)
    assert "at least three" in run_metrics(*args[:-1], success=False)
    path = runs[0] / "rank-1.json"
    row = json.loads(path.read_text())
    row["input_sha256"] = "0" * 64
    path.write_text(json.dumps(row))
    assert "input hashes" in run_metrics(*args, success=False)


@pytest.mark.parametrize("field,value", [("seconds", float("nan")), ("segments", []), ("step", 22)])
def test_invalid_window(tmp_path, field, value):
    run = make_run(tmp_path / "run", 900)
    path = run / "rank-0.json"
    row = json.loads(path.read_text())
    row["steps"][0][field] = value
    path.write_text(json.dumps(row))
    assert "ValueError" in run_metrics(run, success=False)
