"""CPU regression tests for Ling-3.0-tiny CUDA SFT support."""

from __future__ import annotations

import ast
import csv
import functools
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections.abc import Iterator, Sequence
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import Tensor, nn

import torchturbo.ops as turbo_ops
from torchturbo.engine.args import parse_torchturbo_args
from torchturbo.engine.config import EngineConfig, build_from_args
from torchturbo.models.bailing_hybrid import attention
from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import (
    BailingMoeV3Config,
)
from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM
from torchturbo.models.bailing_hybrid.modeling_bailing_moe_v3 import (
    BailingMoeV3MLP,
    BailingMoeV3RMSNorm,
    BailingMoeV3SparseMoeBlock,
)
from torchturbo.models.bailing_hybrid.naive_kda import RMSNormGated
from torchturbo.models.modules.moe.utils import topk_softmax_with_capacity
from torchturbo.ops.providers.native.causal_conv1d import FlaCausalConv1d
from torchturbo.utils.fla_utils import (
    import_fla_causal_conv1d,
    import_fla_rms_norm_gated,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "scripts/runs/bailing_v3"
CUDA_SCRIPT = RUNS_DIR / "swift_sft_cuda.sh"
CUDA_YAML = RUNS_DIR / "sft_cuda.yaml"
BASELINE_SCRIPT = RUNS_DIR / "measure_cuda_baseline.py"
ALIGNMENT_SCRIPT = RUNS_DIR / "verify_cuda_alignment.py"

CPU = torch.device("cpu")
MLA_LAYERS = [3, 7, 11, 15, 19, 23]
NUM_DECODER_LAYERS = 24
IGNORE_INDEX = -100

Record = dict[str, Any]
Capture = tuple[dict[str, str], list[str]]


@pytest.fixture(autouse=True)
def _preserve_cpu_rng() -> Iterator[None]:
    """Keep model and optimizer construction from advancing the global RNG."""
    with torch.random.fork_rng(devices=[]):
        yield


def _load_script_module(
    name: str,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    # Dataclasses resolve postponed annotations through sys.modules.
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def baseline() -> Iterator[ModuleType]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "path", sys.path.copy())
        with torch.random.fork_rng(devices=[]):
            module = _load_script_module(
                "_test_ling_tiny_measure_cuda_baseline",
                BASELINE_SCRIPT,
                patch,
            )
        yield module


@pytest.fixture(scope="module")
def alignment() -> Iterator[ModuleType]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "path", sys.path.copy())
        with torch.random.fork_rng(devices=[]):
            module = _load_script_module(
                "_test_ling_tiny_verify_cuda_alignment",
                ALIGNMENT_SCRIPT,
                patch,
            )
        yield module


def _ling_tiny_config(**overrides: Any) -> BailingMoeV3Config:
    """Build a configuration matching inclusionAI/Ling-3.0-tiny."""
    defaults = dict(
        vocab_size=157184,
        hidden_size=1536,
        intermediate_size=4608,
        num_hidden_layers=NUM_DECODER_LAYERS,
        num_attention_heads=16,
        num_key_value_heads=16,
        first_k_dense_replace=1,
        layer_group_size=4,
        head_dim=128,
        q_lora_rank=256,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        gated_attention_proj_granularity_type="head_wise",
        num_experts=128,
        num_shared_experts=1,
        num_experts_per_tok=8,
        n_group=8,
        topk_group=4,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=512,
        routed_scaling_factor=2.5,
        router_dtype="fp32",
        scoring_func="sigmoid",
        no_kda_lora=True,
        kda_safe_gate=True,
        kda_lower_bound=-5,
        short_conv_kernel_size=4,
        num_nextn_predict_layers=0,
        mtp_loss_scaling_factor=0,
        rope_interleave=True,
    )
    defaults.update(overrides)
    return BailingMoeV3Config(**defaults)


def _block_fla_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate candidate FLA modules from installed package versions."""
    for name in ("fla", "fla.modules", "fla.modules.norm"):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    for name in (
        "fla.modules.convolution",
        "fla.modules.causal_conv1d",
        "fla.modules.fused_norm_gate",
        "fla.modules.norm.fused_norm_gate",
    ):
        monkeypatch.setitem(sys.modules, name, None)


def _mock_distributed(
    monkeypatch: pytest.MonkeyPatch,
    *,
    world_size: int,
    rank: int = 0,
) -> None:
    """Provide process-group metadata without initializing a process group."""
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)


def _assert_engine_enums(
    cfg: EngineConfig,
    *,
    mixed_precision: str = "bf16",
) -> None:
    assert cfg.backend.value == "fsdp2"
    assert cfg.mixed_precision.value == mixed_precision


def test_ling_tiny_config_hybrid_layer_layout_and_zero_mtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Model initialization patches this shared class method.
    monkeypatch.setattr(BailingMoeV3RMSNorm, "forward", BailingMoeV3RMSNorm.forward)
    config = _ling_tiny_config()

    with torch.device("meta"):
        model = TurboBailingMoeV3ForCausalLM(config)

    layers = model.model.layers
    assert len(layers) == NUM_DECODER_LAYERS

    mla_indices = [
        idx
        for idx, layer in enumerate(layers)
        if layer.attention_layer_type == "attention"
    ]
    kda_indices = [
        idx
        for idx, layer in enumerate(layers)
        if layer.attention_layer_type == "linear_attention"
    ]

    assert mla_indices == MLA_LAYERS
    assert kda_indices == [
        idx for idx in range(NUM_DECODER_LAYERS) if idx not in MLA_LAYERS
    ]
    assert isinstance(layers[0].mlp, BailingMoeV3MLP)
    assert isinstance(layers[1].mlp, BailingMoeV3SparseMoeBlock)
    assert len(layers[1].mlp.experts) == 128
    assert model.num_nextn_predict_layers == 0


@pytest.mark.parametrize(
    ("num_mtp_in_ckpt", "engine_mtp_enabled", "num_expected_mtp_layers"),
    [
        (0, False, 0),
        (0, True, 0),
        (1, False, 0),
        (1, True, 1),
    ],
)
def test_init_context_mtp_toggle_behavior(
    num_mtp_in_ckpt: int,
    engine_mtp_enabled: bool,
    num_expected_mtp_layers: int,
) -> None:
    config = _ling_tiny_config(
        num_hidden_layers=4,
        num_experts=8,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        num_nextn_predict_layers=num_mtp_in_ckpt,
        mtp_loss_scaling_factor=0.1 if num_mtp_in_ckpt else 0.0,
    )
    engine_config = EngineConfig.from_dict(
        {"mtp": {"enabled": engine_mtp_enabled, "loss_scaling_factor": 0.1}}
    )

    with TurboBailingMoeV3ForCausalLM.init_context(config, engine_config):
        assert config.num_nextn_predict_layers == num_expected_mtp_layers
        assert config._attn_implementation == "flash_attention_2"


@pytest.mark.parametrize(
    "module_path",
    [
        "fla.modules.convolution",
        "fla.modules.causal_conv1d",
    ],
)
def test_fla_causal_conv1d_supports_old_and_new_fla_layouts(
    monkeypatch: pytest.MonkeyPatch,
    module_path: str,
) -> None:
    calls: list[Record] = []

    def fake_conv(**kwargs: Any) -> tuple[Tensor, None]:
        calls.append(kwargs)
        return kwargs["x"], None

    _block_fla_modules(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        module_path,
        SimpleNamespace(causal_conv1d=fake_conv),
    )

    provider = FlaCausalConv1d()
    assert provider.available() is True

    x = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    out, state = provider(x=x, weight=weight, activation="silu")

    assert out is x
    assert state is None
    assert len(calls) == 1
    assert calls[0]["x"] is x
    assert calls[0]["activation"] == "silu"


def test_fla_utils_precedence_fallthrough_and_error_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def legacy_conv(**kwargs: Any) -> tuple[str, Record]:
        return "legacy", kwargs

    def new_conv(**kwargs: Any) -> tuple[str, Record]:
        return "new", kwargs

    def legacy_norm(*args: Any, **kwargs: Any) -> tuple[str, tuple[Any, ...], Record]:
        return "legacy_norm", args, kwargs

    def new_norm(*args: Any, **kwargs: Any) -> tuple[str, tuple[Any, ...], Record]:
        return "new_norm", args, kwargs

    _block_fla_modules(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        "fla.modules.convolution",
        SimpleNamespace(causal_conv1d=legacy_conv),
    )
    monkeypatch.setitem(
        sys.modules,
        "fla.modules.causal_conv1d",
        SimpleNamespace(causal_conv1d=new_conv),
    )
    monkeypatch.setitem(
        sys.modules,
        "fla.modules.fused_norm_gate",
        SimpleNamespace(rms_norm_gated=legacy_norm),
    )
    monkeypatch.setitem(
        sys.modules,
        "fla.modules.norm.fused_norm_gate",
        SimpleNamespace(rms_norm_gated=new_norm),
    )

    assert import_fla_causal_conv1d() is legacy_conv
    assert import_fla_rms_norm_gated() is legacy_norm

    monkeypatch.setitem(sys.modules, "fla.modules.convolution", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fla.modules.fused_norm_gate", SimpleNamespace())
    assert import_fla_causal_conv1d() is new_conv
    assert import_fla_rms_norm_gated() is new_norm

    monkeypatch.setitem(
        sys.modules,
        "fla.modules.convolution",
        SimpleNamespace(causal_conv1d=None),
    )
    assert import_fla_causal_conv1d() is None
    assert FlaCausalConv1d().available() is False

    _block_fla_modules(monkeypatch)
    assert import_fla_causal_conv1d(optional=True) is None
    assert import_fla_rms_norm_gated(optional=True) is None

    with pytest.raises(ImportError, match="causal_conv1d"):
        import_fla_causal_conv1d()
    with pytest.raises(ImportError, match="rms_norm_gated"):
        import_fla_rms_norm_gated()

    original_import = importlib.import_module

    for candidate, importer in (
        ("fla.modules.convolution", import_fla_causal_conv1d),
        ("fla.modules.fused_norm_gate", import_fla_rms_norm_gated),
    ):
        attempts: list[str] = []

        def failing_import(
            name: str,
            package: str | None = None,
        ) -> ModuleType:
            if name.startswith("fla.modules."):
                attempts.append(name)
            if name == candidate:
                raise ModuleNotFoundError(
                    "No module named 'triton_internal'",
                    name="triton_internal",
                )
            return original_import(name, package)

        with monkeypatch.context() as patch:
            patch.setattr(importlib, "import_module", failing_import)
            assert importlib.import_module("json") is json
            with pytest.raises(ModuleNotFoundError, match="triton_internal") as exc:
                importer(optional=True)

        assert exc.value.name == "triton_internal"
        assert attempts == [candidate]
        assert importlib.import_module is original_import


@pytest.mark.parametrize(
    "module_path",
    [
        "fla.modules.fused_norm_gate",
        "fla.modules.norm.fused_norm_gate",
    ],
)
def test_patch_kda_forward_supports_old_and_new_fla_norm_layouts(
    monkeypatch: pytest.MonkeyPatch,
    module_path: str,
) -> None:
    gated_calls: list[tuple[str, float]] = []

    def gated_norm(
        x: Tensor,
        g: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        activation: str,
        **kwargs: Any,
    ) -> Tensor:
        gated_calls.append((activation, kwargs["eps"]))
        return x

    def fake_conv(**kwargs: Any) -> tuple[Tensor, None]:
        return kwargs["x"], None

    def fake_kda(**kwargs: Any) -> tuple[Tensor, None]:
        return kwargs["v"].unflatten(-1, (kwargs["beta"].shape[-1], -1)), None

    monkeypatch.setattr(
        turbo_ops,
        "ops",
        SimpleNamespace(causal_conv1d=fake_conv, kda=fake_kda),
    )
    _block_fla_modules(monkeypatch)
    monkeypatch.setitem(
        sys.modules,
        module_path,
        SimpleNamespace(rms_norm_gated=gated_norm),
    )

    class DummyKDA(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x

    module = DummyKDA()
    module.mode = "chunk"
    module.no_kda_lora = True
    module.num_heads = 2
    module.head_dim = module.head_k_dim = 2
    module.q_proj = module.k_proj = module.v_proj = nn.Identity()
    module.f_proj = module.g_proj = nn.Identity()
    module.b_proj = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        module.b_proj.weight.fill_(0.25)

    module.q_conv1d = module.k_conv1d = module.v_conv1d = SimpleNamespace(
        weight=torch.ones(4, 1, 2),
        bias=None,
        activation="silu",
    )
    module.A_log = torch.zeros(2)
    module.dt_bias = torch.zeros(4)
    module.safe_gate = True
    module.lower_bound = -5.0
    module.o_norm = RMSNormGated(2, eps=1e-6, activation="sigmoid")
    module.o_proj = nn.Identity()

    attention.patch_kda_forward(DummyKDA, None, 1, 0)
    out, _, _ = module(
        torch.ones(1, 4, 4),
        cu_seqlens=torch.tensor([0, 4], dtype=torch.int32),
    )

    assert out.shape == (1, 4, 4)
    assert torch.isfinite(out).all()
    assert gated_calls == [("sigmoid", 1e-6)]


def test_qwen3_5_modules_use_shared_fla_causal_conv1d_helper() -> None:
    for rel_path in (
        "src/torchturbo/models/qwen3_5/modeling_qwen3_5.py",
        "src/torchturbo/models/qwen3_5_moe/modeling_qwen3_5_moe.py",
    ):
        path = REPO_ROOT / rel_path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports = [
            node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
        ]

        helper_names = {
            alias.asname or alias.name
            for node in imports
            if node.module == "torchturbo.utils.fla_utils"
            for alias in node.names
            if alias.name == "import_fla_causal_conv1d"
        }
        assert helper_names, rel_path

        direct_imports = [
            node
            for node in imports
            if node.module in {
                "fla.modules.convolution",
                "fla.modules.causal_conv1d",
            }
            and any(alias.name == "causal_conv1d" for alias in node.names)
        ]
        assert not direct_imports, rel_path

        assignments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "fla_causal_conv1d"
                for target in node.targets
            )
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in helper_names
            and not node.value.args
            and not node.value.keywords
        ]
        assert assignments, rel_path


def test_sft_cuda_yaml_loads_and_matches_tiny_defaults() -> None:
    tt_args, remaining = parse_torchturbo_args(["--tt_config", str(CUDA_YAML)])
    assert remaining == []

    cfg = build_from_args(tt_args)
    # sft_cuda.yaml delegates BF16 selection to swift_sft_cuda.sh (--bf16 true).
    _assert_engine_enums(cfg, mixed_precision="fp32")
    assert cfg.parallel_plan.sp_size == 1
    assert cfg.parallel_plan.ep_size == 1
    assert cfg.backend_config.reshard_after_forward is True
    assert cfg.backend_config.cpu_offload.enabled is True
    assert cfg.backend_config.cpu_offload.mode.value == "optimizer"
    assert cfg.backend_config.cpu_offload.optimizer_memory_fraction == pytest.approx(0.8)
    assert cfg.moe.aux_loss_coeff == 0.0
    assert cfg.moe.z_loss_coeff == pytest.approx(2.9e-6)
    assert cfg.activation_checkpointing.enabled is True
    assert cfg.activation_checkpointing.use_reentrant is False
    assert cfg.loss_chunk.enabled is True
    assert cfg.loss_chunk.chunk_size == 1024
    assert cfg.mfu.enabled is True
    assert cfg.mfu.card == "a100"
    assert cfg.mtp.enabled is False
    assert cfg.mtp.loss_scaling_factor == 0.0


def _normalize_cli_args(argv: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    for arg in argv:
        if arg.startswith("--") and "=" in arg:
            flag, value = arg.split("=", 1)
            normalized.extend((flag, value))
        else:
            normalized.append(arg)
    return normalized


def _flag_value(argv: Sequence[str], flag: str) -> str:
    assert argv.count(flag) == 1, (flag, argv)
    index = argv.index(flag)
    assert index + 1 < len(argv), (flag, argv)
    return argv[index + 1]


def _install_launcher_stub(bin_dir: Path, bash: str) -> None:
    bin_dir.mkdir()

    # NUL separation preserves empty arguments, spaces, and shell metacharacters.
    stub = (
        f"#!{bash}\n"
        + r"""set -eu
{
    printf '%s\0' "${NPROC_PER_NODE-}" "${GPUS_PER_NODE-}" "${NNODES-}"
    printf '%s\0' "${NODE_RANK-}" "${MASTER_ADDR-}" "${CDPATH-}"
    printf '%s\0' "$0" "$@"
} > "${CAPTURE_FILE}"
printf '%s\n' 'launcher-stub-output'
exit "${STUB_EXIT_CODE:-0}"
"""
    )
    for executable in ("python", "python3", "torchrun", "swift"):
        path = bin_dir / executable
        path.write_text(stub, encoding="utf-8")
        path.chmod(0o700)


def _run_launcher(
    bash: str,
    tmp_path: Path,
    env: dict[str, str],
    **overrides: str | None,
) -> tuple[subprocess.CompletedProcess[str], Capture | None]:
    run_env = env.copy()
    for key, value in overrides.items():
        if value is None:
            run_env.pop(key, None)
        else:
            run_env[key] = value

    capture_file = Path(run_env["CAPTURE_FILE"])
    capture_file.unlink(missing_ok=True)

    result = subprocess.run(
        [bash, str(CUDA_SCRIPT)],
        cwd=tmp_path,
        env=run_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )

    if not capture_file.exists():
        return result, None

    raw = capture_file.read_bytes()
    assert raw.endswith(b"\0")
    fields = raw[:-1].decode("utf-8").split("\0")
    env_names = (
        "NPROC_PER_NODE",
        "GPUS_PER_NODE",
        "NNODES",
        "NODE_RANK",
        "MASTER_ADDR",
        "CDPATH",
    )
    assert len(fields) >= len(env_names) + 1
    captured_env = dict(zip(env_names, fields[: len(env_names)], strict=True))
    return result, (captured_env, fields[len(env_names) :])


def _assert_launcher_success(
    result: subprocess.CompletedProcess[str],
    captured: Capture | None,
    *,
    num_gpus: str,
) -> list[str]:
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert captured is not None
    captured_env, argv = captured
    assert captured_env["CDPATH"] == ""
    assert captured_env["GPUS_PER_NODE"] == num_gpus
    assert captured_env["NNODES"] == "1"

    normalized = _normalize_cli_args(argv)
    nproc_flags = [
        flag
        for flag in ("--nproc_per_node", "--nproc-per-node")
        if flag in normalized
    ]
    if nproc_flags:
        assert len(nproc_flags) == 1
        assert _flag_value(normalized, nproc_flags[0]) == num_gpus
    else:
        assert captured_env["NPROC_PER_NODE"] == num_gpus

    assert captured_env["NPROC_PER_NODE"] != "99"
    assert "launcher-stub-output" in result.stdout
    return argv


def test_swift_sft_cuda_script_contract() -> None:
    raw = CUDA_SCRIPT.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")

    source = raw.decode("utf-8")
    assert source.startswith("#!")
    assert "bash" in source.splitlines()[0]
    assert "ascend" not in source.lower()
    assert "hccl" not in source.lower()
    assert "set -eo pipefail" in source
    assert re.search(r"(?m)^\s*unset\s+CDPATH\s*$", source)

    for declaration in (
        "export NNODES=${NNODES-1}",
        "export GPUS_PER_NODE=${GPUS_PER_NODE-2}",
    ):
        assert declaration in source

    for variable in (
        "GPUS_PER_NODE",
        "NNODES",
        "NODE_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "MODEL",
        "DATASET",
        "OUTPUT_DIR",
        "LOG_FILE",
        "PACKING",
        "SEQ_LEN",
        "MAX_STEPS",
        "SAVE_STEPS",
        "SEED",
        "DATA_SEED",
        "RESUME_FROM_CHECKPOINT",
        "PROBE_FILE",
        "PROBE_OVERWRITE",
    ):
        assert re.search(rf"\b{variable}\b", source), variable

    for flag in (
        "--tt_config",
        "--model",
        "--model_type",
        "--template",
        "--dataset",
        "--output_dir",
        "--bf16",
        "--tuner_type",
        "--loss_scale",
        "--packing",
        "--packing_length",
        "--max_steps",
        "--save_steps",
        "--seed",
        "--data_seed",
        "--resume_from_checkpoint",
        "--probe-file",
        "--overwrite",
    ):
        assert flag in source, flag

    assert "sft_cuda.yaml" in source
    assert "measure_cuda_baseline.py" in source
    assert 'mkdir -p -- "${OUTPUT_DIR}" "$(dirname -- "${LOG_FILE}")"' in source
    assert 'tee -a -- "${LOG_FILE}"' in source

    for field in (
        "max_steps",
        "save_steps",
        "seed",
        "data_seed",
        "resume_from_checkpoint",
    ):
        assert re.search(rf"\b{field}\s*[:=]", source), field


@pytest.mark.parametrize("num_gpus", ("1", "4", "8"))
def test_swift_sft_cuda_script_behavior(
    tmp_path: Path,
    num_gpus: str,
) -> None:
    if os.name == "nt":
        pytest.skip("The CUDA launcher requires a POSIX Bash environment.")

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is unavailable.")

    bin_dir = tmp_path / "stub executables"
    _install_launcher_stub(bin_dir, bash)

    model_path = tmp_path / "model directory"
    dataset = tmp_path / "training data.jsonl"
    output_dir = tmp_path / "output directory"
    log_dir = tmp_path / "log directory"
    log_prefix = log_dir / "training log"
    checkpoint = tmp_path / "checkpoint directory" / "checkpoint-7"
    probe_file = tmp_path / "probe directory" / "baseline probe.jsonl"

    model_path.mkdir()
    dataset.write_text("{}\n", encoding="utf-8")
    checkpoint.mkdir(parents=True)

    env = {
        "PATH": os.pathsep.join((str(bin_dir), os.defpath)),
        "HOME": str(tmp_path),
        "LANG": "C",
        "CDPATH": str(tmp_path / "unexpected cdpath"),
        "CAPTURE_FILE": str(tmp_path / "captured arguments.bin"),
        "GPUS_PER_NODE": num_gpus,
        "NPROC_PER_NODE": "99",
        "MODEL": str(model_path),
        "DATASET": str(dataset),
        "OUTPUT_DIR": str(output_dir),
        "LOG_FILE_PREFIX": str(log_prefix),
        "PACKING": "true",
        "SEQ_LEN": "2048",
        "MAX_STEPS": "110",
        "SAVE_STEPS": "25",
        "SEED": "123",
        "DATA_SEED": "456",
        "RESUME_FROM_CHECKPOINT": str(checkpoint),
    }

    result, captured = _run_launcher(bash, tmp_path, env)
    argv = _assert_launcher_success(result, captured, num_gpus=num_gpus)
    assert not any(Path(arg).name == BASELINE_SCRIPT.name for arg in argv)

    swift_tail_norm = _normalize_cli_args(argv)
    expected_flags = {
        "--model": str(model_path),
        "--dataset": str(dataset),
        "--output_dir": str(output_dir),
        "--bf16": "true",
        "--tuner_type": "full",
        "--template": "ling_v3",
        "--model_type": "turbo_bailing_hybrid",
        "--loss_scale": "ignore_empty_think",
        "--max_length": "2048",
        "--packing": "true",
        "--packing_length": "2048",
        "--max_steps": "110",
        "--save_steps": "25",
        "--seed": "123",
        "--data_seed": "456",
        "--resume_from_checkpoint": str(checkpoint),
    }

    for flag, expected in expected_flags.items():
        assert _flag_value(swift_tail_norm, flag) == expected, flag

    assert Path(_flag_value(swift_tail_norm, "--tt_config")).resolve() == CUDA_YAML
    assert output_dir.is_dir()
    log_files = sorted(log_dir.glob("training log-*.log"))
    assert len(log_files) == 1
    log_file = log_files[0]
    log = log_file.read_text(encoding="utf-8")
    assert "launcher-stub-output" in log

    startup_log = "\n".join((result.stdout, result.stderr, log))
    for field, value in (
        ("max_steps", "110"),
        ("save_steps", "25"),
        ("seed", "123"),
        ("data_seed", "456"),
        ("resume_from_checkpoint", str(checkpoint)),
    ):
        assert re.search(
            rf"\b{field}\s*[:=]\s*{re.escape(value)}(?:\s|$)",
            startup_log,
        ), field

    for overwrite in ("false", "true"):
        result, captured = _run_launcher(
            bash,
            tmp_path,
            env,
            PROBE_FILE=str(probe_file),
            PROBE_OVERWRITE=overwrite,
        )
        argv = _assert_launcher_success(result, captured, num_gpus=num_gpus)
        probe_indices = [
            index
            for index, arg in enumerate(argv)
            if Path(arg).name == BASELINE_SCRIPT.name
        ]
        assert len(probe_indices) == 1
        probe_args = argv[probe_indices[0] + 1 :]
        assert probe_args[0] == "run"
        assert probe_args.count("--") == 1

        separator = probe_args.index("--")
        probe_options = _normalize_cli_args(probe_args[1:separator])
        assert _flag_value(probe_options, "--probe-file") == str(probe_file)
        assert probe_options.count("--overwrite") == int(overwrite == "true")

        swift_tail_norm = _normalize_cli_args(probe_args[separator + 1 :])
        assert "--overwrite" not in swift_tail_norm
        assert "--probe-file" not in swift_tail_norm

        for flag, expected in expected_flags.items():
            assert _flag_value(swift_tail_norm, flag) == expected, flag

    # Exercise validation once to keep the subprocess matrix small.
    if num_gpus == "1":
        invalid_cases: list[dict[str, str | None]] = [
            {"GPUS_PER_NODE": value} for value in ("", "0", "08", "1+1", "-2")
        ]
        invalid_cases.extend(
            {"NNODES": value} for value in ("", "0", "08", "1+1", "-2")
        )
        invalid_cases.extend(
            [
                {"NODE_RANK": "worker"},
                {"NODE_RANK": "-1"},
                {"NODE_RANK": "01"},
                {"NODE_RANK": "1", "NNODES": "1"},
                {
                    "NNODES": "2",
                    "NODE_RANK": "2",
                    "MASTER_ADDR": "127.0.0.1",
                },
                {
                    "NNODES": "2",
                    "NODE_RANK": None,
                    "MASTER_ADDR": "127.0.0.1",
                },
                {
                    "NNODES": "2",
                    "NODE_RANK": "",
                    "MASTER_ADDR": "127.0.0.1",
                },
                {
                    "NNODES": "2",
                    "NODE_RANK": "1",
                    "MASTER_ADDR": None,
                },
                {
                    "NNODES": "2",
                    "NODE_RANK": "1",
                    "MASTER_ADDR": "",
                },
                {"PACKING": "invalid"},
                {"PACKING": "sometimes"},
            ]
        )

        for overrides in invalid_cases:
            result, captured = _run_launcher(bash, tmp_path, env, **overrides)
            assert result.returncode == 2, (
                overrides,
                result.stdout,
                result.stderr,
            )
            assert captured is None, overrides

        result, captured = _run_launcher(
            bash,
            tmp_path,
            env,
            GPUS_PER_NODE=None,
            NNODES=None,
        )
        _assert_launcher_success(result, captured, num_gpus="2")

        result, captured = _run_launcher(
            bash,
            tmp_path,
            env,
            NNODES="2",
            NODE_RANK="1",
            MASTER_ADDR="127.0.0.1",
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert captured is not None
        captured_env, _ = captured
        assert captured_env["NNODES"] == "2"
        assert captured_env["NODE_RANK"] == "1"
        assert captured_env["MASTER_ADDR"] == "127.0.0.1"

        existing_logs = set(log_dir.glob("training log-*.log"))
        result, captured = _run_launcher(
            bash,
            tmp_path,
            env,
            STUB_EXIT_CODE="37",
        )
        assert result.returncode == 37, (result.stdout, result.stderr)
        assert captured is not None
        new_logs = set(log_dir.glob("training log-*.log")) - existing_logs
        assert len(new_logs) == 1
        assert "launcher-stub-output" in next(iter(new_logs)).read_text(
            encoding="utf-8"
        )


class _OneParameterModel(nn.Module):
    def __init__(self, values: Sequence[float]) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(values, dtype=torch.float32))


def test_baseline_param_deltas_normalizes_locally_before_cross_rank_max(
    baseline: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = baseline
    model = _OneParameterModel([2.0, 2.0, 2.0, 2.0])
    snapshot = mod._local_sample(model.weight, max_samples=4)

    assert isinstance(snapshot, mod._ParamSnapshot)
    assert snapshot.local_numel == 4
    assert snapshot.stride == 1
    torch.testing.assert_close(
        snapshot.sample,
        torch.full((4,), 2.0),
        rtol=0,
        atol=0,
    )

    with torch.no_grad():
        model.weight[0] += 1.0

    # The snapshot must own its storage independently of the live parameter.
    torch.testing.assert_close(
        snapshot.sample,
        torch.full((4,), 2.0),
        rtol=0,
        atol=0,
    )

    gather_calls: list[Any] = []
    expected_local_rel = 1.0 / (4.0 + 1e-8)

    def fake_gather(item: Any) -> list[Any]:
        gather_calls.append(item)
        local_values, local_error = item
        assert local_error is None
        assert set(local_values) == {"weight"}
        diff, local_rel, count = local_values["weight"]
        assert diff == pytest.approx(1.0)
        assert local_rel == pytest.approx(expected_local_rel)
        assert count == 4

        # Rank 1 owns 3 sampled elements with a smaller L2 delta (0.5)
        # normalized locally against a smaller baseline to 0.75.
        return [item, ({"weight": (0.5, 0.75, 3)}, None)]

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=2)
        patch.setattr(mod, "_gather", fake_gather)
        deltas = mod._compute_param_deltas(model, {"weight": snapshot})

    assert len(gather_calls) == 1
    assert set(deltas) == {"weight"}
    weight_delta = deltas["weight"]
    assert weight_delta["num_sampled_elements_per_rank"] == [4, 3]
    assert weight_delta["num_sampled_elements"] == 7
    assert weight_delta["sampled_delta_l2"] == pytest.approx(1.0)
    assert weight_delta["sampled_rel_delta"] == pytest.approx(0.75)
    assert weight_delta["updated"] is True

    # Legacy tensor snapshots remain supported.
    with monkeypatch.context() as patch:
        patch.setattr(mod, "_gather", lambda item: [item])
        legacy = mod._compute_param_deltas(
            model,
            {"weight": snapshot.sample.clone()},
        )
    assert legacy["weight"]["num_sampled_elements"] == 4
    assert legacy["weight"]["sampled_delta_l2"] == pytest.approx(1.0)
    assert legacy["weight"]["sampled_rel_delta"] == pytest.approx(
        expected_local_rel
    )
    assert legacy["weight"]["updated"] is True

    for local_numel, stride in ((5, 1), (4, 2)):
        incompatible = mod._ParamSnapshot(
            sample=snapshot.sample.clone(),
            local_numel=local_numel,
            stride=stride,
        )
        assert incompatible.sample.shape == snapshot.sample.shape

        with monkeypatch.context() as patch:
            patch.setattr(mod, "_gather", lambda item: [item])
            with pytest.raises(
                (ValueError, RuntimeError),
                match=r"(?i)weight|incompatible|sampling|stride|numel",
            ):
                mod._compute_param_deltas(model, {"weight": incompatible})

    larger = _OneParameterModel([float(i) for i in range(8)])
    strided = mod._local_sample(larger.weight, max_samples=4)
    assert strided.local_numel == 8
    assert strided.stride == 2
    torch.testing.assert_close(
        strided.sample,
        torch.tensor([0.0, 2.0, 4.0, 6.0]),
        rtol=0,
        atol=0,
    )


def _loaded_swift_trainer_modules() -> tuple[ModuleType, ModuleType]:
    """Find the trainer modules loaded by the real callback installation."""
    modules = {
        name: module
        for name, module in tuple(sys.modules.items())
        if name.startswith("torchturbo.")
        and "swift" in name
        and isinstance(module, ModuleType)
    }
    trainers = [
        module
        for name, module in modules.items()
        if "trainer" in name and "_cls" in vars(module)
    ]
    factories = [
        module
        for name, module in modules.items()
        if name.endswith(".trainer_factory") and "_cached" in vars(module)
    ]

    assert len(trainers) == 1, [module.__name__ for module in trainers]
    assert len(factories) == 1, [module.__name__ for module in factories]
    return trainers[0], factories[0]


def test_baseline_run_dispatch_and_trainer_factory_cache(
    baseline: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mod = baseline
    path = tmp_path / "probe with spaces.jsonl"
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")

    # Load the same lazy modules used by the callback installation.
    with mod._install_probe_callback(path, overwrite=False):
        trainer_module, trainer_factory = _loaded_swift_trainer_modules()

    class WarmTrainer:
        pass

    class UnrelatedTrainer:
        pass

    cache_key = "TurboSeq2SeqTrainer"
    with monkeypatch.context() as patch:
        patch.setattr(trainer_module, "_cls", WarmTrainer)
        patch.setitem(trainer_factory._cached, cache_key, WarmTrainer)
        patch.setitem(trainer_factory._cached, "UnrelatedTrainer", UnrelatedTrainer)

        with mod._install_probe_callback(path, overwrite=False):
            assert trainer_module._cls is None
            assert cache_key not in trainer_factory._cached
            assert trainer_factory._cached["UnrelatedTrainer"] is UnrelatedTrainer

        assert trainer_module._cls is WarmTrainer
        assert trainer_factory._cached[cache_key] is WarmTrainer

        with pytest.raises(RuntimeError, match="callback-scope-failure"):
            with mod._install_probe_callback(path, overwrite=True):
                assert trainer_module._cls is None
                assert cache_key not in trainer_factory._cached
                raise RuntimeError("callback-scope-failure")

        assert trainer_module._cls is WarmTrainer
        assert trainer_factory._cached[cache_key] is WarmTrainer
        assert trainer_factory._cached["UnrelatedTrainer"] is UnrelatedTrainer

    swift_args = [
        "--model",
        str(tmp_path / "model with spaces"),
        "--max_steps",
        "2",
    ]
    original_argv = sys.argv.copy()
    dispatched: list[tuple[Path, str | None, list[str]]] = []

    def failing_run_path(
        path_name: str,
        init_globals: dict[str, Any] | None = None,
        run_name: str | None = None,
    ) -> dict[str, Any]:
        dispatched.append((Path(path_name), run_name, sys.argv.copy()))
        raise SystemExit(17)

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "set_device", lambda device: None)
        patch.setattr(mod.runpy, "run_path", failing_run_path)

        with pytest.raises(SystemExit) as exc:
            mod._run(path, overwrite=False, swift_args=swift_args)
        assert exc.value.code == 17
        assert len(dispatched) == 1
        assert dispatched[0][1] == "__main__"
        assert dispatched[0][2][1:] == swift_args
        assert sys.argv == original_argv

        with pytest.raises(SystemExit) as exc:
            mod.main(["run", "--probe-file", str(path), "--", *swift_args])
        assert exc.value.code == 17
        assert len(dispatched) == 2
        assert dispatched[1][2][1:] == swift_args
        assert sys.argv == original_argv

    def no_training_run_path(
        path_name: str,
        init_globals: dict[str, Any] | None = None,
        run_name: str | None = None,
    ) -> dict[str, Any]:
        dispatched.append((Path(path_name), run_name, sys.argv.copy()))
        return {}

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "set_device", lambda device: None)
        patch.setattr(mod.runpy, "run_path", no_training_run_path)
        with pytest.raises(RuntimeError, match=r"(?i)probe|callback|train.begin"):
            mod._run(path, overwrite=True, swift_args=swift_args)

    assert len(dispatched) == 3
    assert sys.argv == original_argv

    original_bytes = b'{"event":"existing-probe"}\n'
    path.write_bytes(original_bytes)

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "set_device", lambda device: None)
        patch.setattr(mod.runpy, "run_path", failing_run_path)
        patch.setenv("WORLD_SIZE", "2")

        with pytest.raises(SystemExit) as exc:
            mod._run(path, overwrite=False, swift_args=swift_args)
        assert exc.value.code == 17

    assert len(dispatched) == 4
    assert path.read_bytes() == original_bytes
    assert sys.argv == original_argv


def _probe_token_counts(probe: Any) -> tuple[int, int]:
    """Read the accumulated microbatch counters without performing a collective."""
    effective = sum(int(tensor.item()) for tensor in probe.step_token_tensors)
    supervised = sum(
        int(tensor.item()) for tensor in probe.step_supervised_tensors
    )
    return effective, supervised


def _packed_token_inputs(labels: Sequence[int]) -> dict[str, Tensor]:
    return {
        "input_ids": torch.tensor([[10, 11, 12, 20, 21]], dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
        "cu_seq_lens_q": torch.tensor([0, 3, 5], dtype=torch.int32),
    }


def test_baseline_probe_record_tokens(
    baseline: ModuleType,
    tmp_path: Path,
) -> None:
    mod = baseline
    path = tmp_path / "tokens.jsonl"

    packed = _packed_token_inputs([10, 11, 12, 20, 21])
    packed_masked = _packed_token_inputs([-100, 11, 12, -100, 21])
    unpacked = {
        "input_ids": torch.tensor([[10, 11, 12, 13, 14]]),
        "labels": torch.tensor([[10, 11, 12, 13, 14]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 0]]),
    }
    all_masked = {
        "input_ids": torch.tensor([[10, 11, 12, 13]]),
        "labels": torch.full((1, 4), IGNORE_INDEX, dtype=torch.long),
        "attention_mask": torch.ones((1, 4), dtype=torch.long),
    }

    cases = (
        (packed, (5, 3)),
        (packed_masked, (5, 3)),
        (unpacked, (3, 2)),
        (all_masked, (4, 0)),
    )

    for inputs, expected in cases:
        probe = mod._Probe(path, overwrite=False)
        original = {name: value.clone() for name, value in inputs.items()}
        probe.record_tokens(inputs)
        assert probe._step_error is None
        assert _probe_token_counts(probe) == expected
        for name, value in original.items():
            torch.testing.assert_close(inputs[name], value, rtol=0, atol=0)

    probe = mod._Probe(path, overwrite=False)
    for inputs, _ in cases:
        probe.record_tokens(inputs)
    assert probe._step_error is None
    assert _probe_token_counts(probe) == (17, 8)

    # The shifted attention mask must exclude non-padding labels in padded slots.
    probe = mod._Probe(path, overwrite=False)
    probe.record_tokens(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
            "labels": torch.tensor([[1, 2, -100, 4], [5, 6, 7, 8]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
        }
    )
    assert probe._step_error is None
    assert _probe_token_counts(probe) == (5, 2)

    invalid_inputs = (
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "labels": torch.tensor([[1, 2, 3]]),
        },
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "labels": torch.tensor([1, 2, 3]),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "labels": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones((3,), dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "labels": torch.tensor([[1, 2, 3]]),
            "cu_seq_lens_q": torch.empty((0,), dtype=torch.int32),
        },
    )

    for inputs in invalid_inputs:
        probe = mod._Probe(path, overwrite=False)
        probe.record_tokens(inputs)
        assert probe._step_error is not None
        assert "ValueError" in str(probe._step_error) or isinstance(
            probe._step_error,
            ValueError,
        )


def test_baseline_distributed_error_propagation_and_deferred_log_errors(
    baseline: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mod = baseline
    remote_errors: list[Any] = []

    def capture_file_error(item: Any) -> list[Any]:
        remote_errors.append(item)
        return [item, None]

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=2, rank=0)
        patch.setattr(mod, "_gather", capture_file_error)

        with pytest.raises(
            (FileExistsError, RuntimeError),
            match="rank-zero-existing-file",
        ):
            with mod._synchronized_errors():
                raise FileExistsError("rank-zero-existing-file")

    assert len(remote_errors) == 1
    assert remote_errors[0] is not None

    def replay_file_error(item: Any) -> list[Any]:
        assert item is None
        return [remote_errors[0], item]

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=2, rank=1)
        patch.setattr(mod, "_gather", replay_file_error)

        with pytest.raises(
            (FileExistsError, RuntimeError),
            match="rank-zero-existing-file",
        ):
            with mod._synchronized_errors():
                pass

    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=0.01)
    optimizer.param_groups[0]["lr"] = float("nan")
    optimizer_errors: list[Any] = []

    def capture_optimizer_error(item: Any) -> list[Any]:
        optimizer_errors.append(item)
        local_state, local_error = item
        assert local_error is not None
        return [item, (local_state, None)]

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=2, rank=0)
        patch.setattr(mod, "_gather", capture_optimizer_error)
        with pytest.raises(FloatingPointError, match=r"(?i)lr|learning.rate|finite"):
            mod._optimizer_state(optimizer, None)

    assert len(optimizer_errors) == 1
    optimizer.param_groups[0]["lr"] = 0.01

    def replay_optimizer_error(item: Any) -> list[Any]:
        local_state, local_error = item
        assert local_error is None
        assert local_state is not None
        return [optimizer_errors[0], item]

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=2, rank=1)
        patch.setattr(mod, "_gather", replay_optimizer_error)
        with pytest.raises(FloatingPointError, match=r"(?i)lr|learning.rate|finite"):
            mod._optimizer_state(optimizer, None)

    probe_path = tmp_path / "log-write-error.jsonl"
    probe = mod._Probe(probe_path, overwrite=False)
    probe.started = True
    probe.is_primary = True
    probe.world_size = 2
    state = SimpleNamespace(
        global_step=1,
        epoch=0.5,
        max_steps=2,
        is_world_process_zero=True,
    )
    args = SimpleNamespace(
        process_index=0,
        local_rank=0,
        output_dir=str(tmp_path),
    )
    control = SimpleNamespace()
    collective_calls: list[str] = []
    write_attempts: list[Path] = []
    original_open = Path.open

    def forbidden_gather(item: Any) -> list[Any]:
        collective_calls.append("gather")
        pytest.fail("on_log must not gather across ranks")

    def forbidden_barrier(*args: Any, **kwargs: Any) -> None:
        collective_calls.append("barrier")
        pytest.fail("on_log must not enter a distributed barrier")

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == probe_path:
            write_attempts.append(self)
            raise OSError("deferred-log-write-failure")
        return original_open(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=2, rank=0)
        patch.setattr(mod, "_gather", forbidden_gather)
        patch.setattr(dist, "barrier", forbidden_barrier)
        patch.setattr(Path, "open", failing_open)

        probe.on_log(
            args,
            state,
            control,
            logs={"loss": 1.25, "learning_rate": 0.01},
        )

    assert write_attempts == [probe_path]
    assert collective_calls == []
    assert probe._pending_log_error is not None
    assert "deferred-log-write-failure" in str(probe._pending_log_error)

    with monkeypatch.context() as patch:
        patch.setattr(mod, "_gather", lambda item: [item])
        with pytest.raises(
            (OSError, RuntimeError),
            match="deferred-log-write-failure",
        ):
            with mod._synchronized_errors(probe._pending_log_error):
                pass


def _lr_schedule(
    current_step: int,
    *,
    num_training_steps: int,
    num_warmup_steps: int,
    min_lr_rate: float,
) -> float:
    if current_step < num_warmup_steps:
        return current_step / max(1, num_warmup_steps)
    progress = (current_step - num_warmup_steps) / max(
        1,
        num_training_steps - num_warmup_steps,
    )
    return max(min_lr_rate, 1.0 - progress)


def test_baseline_unwrap_optimizer_and_scheduler_metadata(
    baseline: ModuleType,
) -> None:
    from accelerate.optimizer import AcceleratedOptimizer

    mod = baseline
    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=0.1)

    # Avoid Accelerate state initialization and device discovery.
    wrapped = object.__new__(AcceleratedOptimizer)
    wrapped.optimizer = optimizer
    assert isinstance(wrapped, torch.optim.Optimizer)
    assert mod._unwrap_optimizer(wrapped) is optimizer
    assert mod._unwrap_optimizer(optimizer) is optimizer

    schedule = functools.partial(
        _lr_schedule,
        num_training_steps=110,
        num_warmup_steps=6,
        min_lr_rate=0.01,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    metadata = mod._scheduler_metadata(scheduler)

    assert metadata == {
        "has_scheduler": True,
        "scheduler_horizon_steps": 110,
        "scheduler_warmup_steps": 6,
        "scheduler_min_lr_rate": 0.01,
    }

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=73,
        eta_min=0.001,
    )
    cosine_metadata = mod._scheduler_metadata(cosine)
    assert cosine_metadata["has_scheduler"] is True
    assert cosine_metadata["scheduler_horizon_steps"] == 73

    unknown = SimpleNamespace(
        last_epoch=7,
        max_steps=999,
        state=SimpleNamespace(max_steps=999),
    )
    unknown_metadata = mod._scheduler_metadata(unknown)
    if unknown_metadata is not None:
        assert unknown_metadata == {
            "has_scheduler": True,
            "scheduler_horizon_steps": None,
            "scheduler_warmup_steps": None,
            "scheduler_min_lr_rate": None,
        }

    absent_metadata = mod._scheduler_metadata(None)
    if absent_metadata is not None:
        assert absent_metadata == {
            "has_scheduler": False,
            "scheduler_horizon_steps": None,
            "scheduler_warmup_steps": None,
            "scheduler_min_lr_rate": None,
        }


def _make_optimizer_record(global_step: int, world_size: int) -> Record:
    per_rank = [
        {
            "min_optimizer_step": global_step,
            "max_optimizer_step": global_step,
            "num_state_params": 8,
            "num_params_with_step": 8,
            "scheduler_last_epoch": global_step,
            "param_group_lrs": [0.001],
        }
        for _ in range(world_size)
    ]
    return {
        "optimizer_step": global_step,
        "lr": [0.001],
        "param_group_lrs": [0.001],
        "has_scheduler": True,
        "scheduler_last_epoch": global_step,
        "scheduler_horizon_steps": 110,
        "scheduler_warmup_steps": 6,
        "scheduler_min_lr_rate": 0.01,
        "lr_scheduler_type": "cosine_with_min_lr",
        "optimizer_state_per_rank": per_rank,
    }


def _make_probe_run_records(
    *,
    world_size: int,
    run_id: str = "run-0",
    begin_step: int = 0,
    num_steps: int = 3,
) -> list[Record]:
    """Build one bounded run with independently computed rank aggregates."""
    assert world_size >= 1
    assert num_steps >= 1

    def boundary(event: str, global_step: int) -> Record:
        record: Record = {
            "event": event,
            "run_id": run_id,
            "world_size": world_size,
            "global_step": global_step,
            "max_steps": 110,
            **_make_optimizer_record(global_step, world_size),
        }
        if event == "train_end":
            sampled = [16 + rank for rank in range(world_size)]
            record["num_matched_params"] = 1
            record["param_deltas"] = {
                "model.embed_tokens.weight": {
                    "num_sampled_elements": sum(sampled),
                    "num_sampled_elements_per_rank": sampled,
                    "sampled_delta_l2": 0.001,
                    "sampled_rel_delta": 0.00025,
                    "updated": True,
                }
            }
        return record

    records = [boundary("train_begin", begin_step)]
    for offset in range(1, num_steps + 1):
        global_step = begin_step + offset
        step_times = [
            0.125 * offset + 0.015625 * (rank + 1)
            for rank in range(world_size)
        ]
        effective = [
            64 + 8 * offset + 3 * rank for rank in range(world_size)
        ]
        supervised = [
            24 + 4 * offset + rank for rank in range(world_size)
        ]
        peak_allocated = [
            10.0 + offset + 0.25 * rank for rank in range(world_size)
        ]
        peak_reserved = [
            16.0 + offset + 0.5 * rank for rank in range(world_size)
        ]

        records.append(
            {
                "event": "step",
                "run_id": run_id,
                "world_size": world_size,
                "global_step": global_step,
                "global_step_per_rank": [global_step] * world_size,
                "num_microbatches_per_rank": [1] * world_size,
                "step_time_s": max(step_times),
                "step_time_s_per_rank": step_times,
                "num_effective_tokens": sum(effective),
                "num_effective_tokens_per_rank": effective,
                "num_supervised_tokens": sum(supervised),
                "num_supervised_tokens_per_rank": supervised,
                "peak_allocated_gib_per_rank": peak_allocated,
                "peak_reserved_gib_per_rank": peak_reserved,
            }
        )
        records.append(
            {
                "event": "log",
                "run_id": run_id,
                "world_size": world_size,
                "global_step": global_step,
                "loss": 2.0 - offset * 0.125,
                "learning_rate": 0.001,
            }
        )

    records.append(boundary("train_end", begin_step + num_steps))
    return records


def _write_probe_records(path: Path, records: Sequence[Record]) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    return path


def _step_records(records: Sequence[Record]) -> list[Record]:
    return [record for record in records if record["event"] == "step"]


def _find_resume_pairs(value: Any) -> list[Record]:
    if isinstance(value, dict):
        if "scheduler_last_epoch_match" in value and "status" in value:
            return [value]
        return [
            pair
            for child in value.values()
            for pair in _find_resume_pairs(child)
        ]
    if isinstance(value, list):
        return [
            pair
            for child in value
            for pair in _find_resume_pairs(child)
        ]
    return []


@pytest.mark.parametrize("world_size", (1, 2, 4, 8))
def test_baseline_summarize_probe_files(
    baseline: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    world_size: int,
) -> None:
    mod = baseline
    records = _make_probe_run_records(world_size=world_size)
    steps = _step_records(records)
    assert len(steps) == 3

    for step in steps:
        assert len(step["peak_allocated_gib_per_rank"]) == world_size
        assert len(step["peak_reserved_gib_per_rank"]) == world_size
        assert step["step_time_s"] == max(step["step_time_s_per_rank"])
        assert step["num_effective_tokens"] == sum(
            step["num_effective_tokens_per_rank"]
        )
        assert step["num_supervised_tokens"] == sum(
            step["num_supervised_tokens_per_rank"]
        )

    assert len({step["num_effective_tokens"] for step in steps}) == 3
    assert len({step["num_supervised_tokens"] for step in steps}) == 3
    assert len(
        {step["peak_allocated_gib_per_rank"][-1] for step in steps}
    ) == 3

    path = _write_probe_records(tmp_path / "baseline.jsonl", records)
    output_dir = tmp_path / "summary with spaces"
    replacements: list[tuple[Path, Path]] = []
    original_replace = os.replace

    def recording_replace(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
        **kwargs: Any,
    ) -> None:
        source = Path(src)
        destination = Path(dst)
        if destination.name in {"loss_curve.csv", "baseline_summary.json"}:
            assert source != destination
            assert source.parent.resolve() == destination.parent.resolve()
            assert source.is_file()
            assert source.stat().st_size > 0
            replacements.append((source, destination))
        original_replace(src, dst, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", recording_replace)
        summary = mod.summarize_probe_files(
            [path],
            warmup_steps=1,
            output_dir=output_dir,
        )

    csv_path = output_dir / "loss_curve.csv"
    json_path = output_dir / "baseline_summary.json"
    assert csv_path.is_file()
    assert json_path.is_file()
    assert len(replacements) == 2
    assert {dst.resolve() for _, dst in replacements} == {
        csv_path.resolve(),
        json_path.resolve(),
    }
    assert all(not src.exists() for src, _ in replacements)

    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert stored == summary
    assert stored["world_size"] == world_size
    assert stored["warmup_steps_requested"] == 1
    assert stored["warmup_steps_excluded_actual"] == 1

    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    logs = [record for record in records if record["event"] == "log"]
    assert len(rows) == len(logs)
    assert [int(row["global_step"]) for row in rows] == [1, 2, 3]
    assert [float(row["loss"]) for row in rows] == pytest.approx(
        [record["loss"] for record in logs]
    )
    assert [float(row["learning_rate"]) for row in rows] == pytest.approx(
        [record["learning_rate"] for record in logs]
    )

    measured = steps[1:]
    num_effective_tokens = sum(
        step["num_effective_tokens"] for step in measured
    )
    num_supervised_tokens = sum(
        step["num_supervised_tokens"] for step in measured
    )
    total_time_s = sum(step["step_time_s"] for step in measured)

    assert stored["num_steps"] == len(steps)
    assert stored["num_steady_steps"] == len(measured)
    assert stored["aggregate_effective_tokens_per_s"] == pytest.approx(
        num_effective_tokens / total_time_s
    )
    assert stored["aggregate_supervised_tokens_per_s"] == pytest.approx(
        num_supervised_tokens / total_time_s
    )

    expected_peak_per_rank = [
        max(step["peak_allocated_gib_per_rank"][rank] for step in steps)
        for rank in range(world_size)
    ]
    assert stored["peak_allocated_gib_per_rank"] == pytest.approx(
        expected_peak_per_rank
    )


def test_baseline_resume_continuity_and_input_integrity(
    baseline: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    mod = baseline
    assert mod._combine_tri_state([True, True]) is True
    assert mod._combine_tri_state([True, None]) is None
    assert mod._combine_tri_state([None, False]) is False
    assert mod._combine_tri_state([False, None]) is False

    previous = _make_optimizer_record(101, 3)
    following = deepcopy(previous)
    assert mod._rank_scheduler_match(previous, following) is True
    assert mod._optimizer_steps_match(previous, following) is True

    following["optimizer_state_per_rank"][1]["scheduler_last_epoch"] = None
    assert mod._rank_scheduler_match(previous, following) is None
    following["optimizer_state_per_rank"][2]["scheduler_last_epoch"] = 102
    assert mod._rank_scheduler_match(previous, following) is False

    following = deepcopy(previous)
    following["optimizer_step"] = 102
    following["optimizer_state_per_rank"][2]["max_optimizer_step"] = 102
    assert mod._optimizer_steps_match(previous, following) is False

    first = _make_probe_run_records(
        world_size=2,
        run_id="before-resume",
        begin_step=99,
        num_steps=2,
    )
    second = _make_probe_run_records(
        world_size=2,
        run_id="after-resume",
        begin_step=101,
        num_steps=2,
    )
    first_path = _write_probe_records(tmp_path / "first.jsonl", first)
    second_path = _write_probe_records(tmp_path / "second.jsonl", second)

    def summarize_pair(records: Sequence[Record], name: str) -> Record:
        _write_probe_records(second_path, records)
        summary = mod.summarize_probe_files(
            [first_path, second_path],
            warmup_steps=0,
            output_dir=tmp_path / name,
        )
        pairs = _find_resume_pairs(summary)
        assert len(pairs) == 1
        return pairs[0]

    pair = summarize_pair(second, "valid-resume")
    assert pair["status"] == "passed"
    assert pair["scheduler_last_epoch_match"] is True
    assert pair["rank_scheduler_match"] is True
    assert pair["lr_scheduler_type_match"] is True
    assert pair["strict_horizon_match"] is True

    missing_epoch = deepcopy(second)
    begin = missing_epoch[0]
    begin["scheduler_last_epoch"] = None
    for rank_state in begin["optimizer_state_per_rank"]:
        rank_state["scheduler_last_epoch"] = None

    pair = summarize_pair(missing_epoch, "missing-scheduler-epoch")
    assert pair["status"] == "failed"
    assert pair["scheduler_last_epoch_match"] is not True

    rank_mismatch = deepcopy(second)
    rank_mismatch[0]["optimizer_state_per_rank"][1][
        "scheduler_last_epoch"
    ] = 102
    pair = summarize_pair(rank_mismatch, "rank-scheduler-mismatch")
    assert pair["status"] == "failed"
    assert pair["rank_scheduler_match"] is False

    type_mismatch = deepcopy(second)
    begin = type_mismatch[0]
    begin["lr_scheduler_type"] = "linear"
    pair = summarize_pair(type_mismatch, "scheduler-type-mismatch")
    assert pair["status"] == "failed"
    assert pair["lr_scheduler_type_match"] is False

    horizon_mismatch = deepcopy(second)
    begin = horizon_mismatch[0]
    begin["scheduler_horizon_steps"] = 120
    pair = summarize_pair(horizon_mismatch, "scheduler-horizon-mismatch")
    assert pair["status"] == "continuation_only_horizon_changed"
    assert pair["strict_horizon_match"] is False

    invalid_runs: list[tuple[str, list[Record], str]] = []
    for event in ("step", "log", "train_end"):
        records = deepcopy(second)
        record = next(item for item in records if item["event"] == event)
        del record["run_id"]
        invalid_runs.append((f"missing-run-id-{event}", records, r"(?i)run.id"))

    records = deepcopy(second)
    _step_records(records)[0]["run_id"] = "unrelated-run"
    invalid_runs.append(("wrong-run-id", records, r"(?i)run.id"))

    records = deepcopy(second)
    records = [
        record
        for record in records
        if not (
            record["event"] in {"step", "log"} and record["global_step"] == 102
        )
    ]
    assert records[0]["global_step"] == 101
    assert _step_records(records)[0]["global_step"] == 103
    invalid_runs.append(("skipped-first-step", records, r"(?i)step|contiguous"))

    records = _make_probe_run_records(world_size=2, num_steps=3)
    records = [
        record
        for record in records
        if not (
            record["event"] in {"step", "log"} and record["global_step"] == 2
        )
    ]
    invalid_runs.append(("skipped-middle-step", records, r"(?i)step|contiguous"))

    records = deepcopy(second)
    step = _step_records(records)[0]
    step["step_time_s"] = max(step["step_time_s_per_rank"]) + 0.25
    invalid_runs.append(("wrong-step-time", records, r"(?i)step.time|per.rank|max"))

    for field in ("num_effective_tokens", "num_supervised_tokens"):
        records = deepcopy(second)
        step = _step_records(records)[0]
        step[field] += 1
        invalid_runs.append(
            (f"wrong-{field}", records, r"(?i)tokens|per.rank|sum")
        )

    records = deepcopy(second)
    step = _step_records(records)[0]
    step["num_supervised_tokens_per_rank"] = [
        value + 1 for value in step["num_effective_tokens_per_rank"]
    ]
    step["num_supervised_tokens"] = sum(
        step["num_supervised_tokens_per_rank"]
    )
    invalid_runs.append(
        ("too-many-supervised", records, r"(?i)supervised|effective")
    )

    records = deepcopy(second)
    end_record = records[-1]
    delta = end_record["param_deltas"]["model.embed_tokens.weight"]
    delta["num_sampled_elements_per_rank"] = [delta["num_sampled_elements"]]
    invalid_runs.append(
        ("wrong-sample-rank-count", records, r"(?i)sample|rank|world.size")
    )

    records = deepcopy(second)
    _step_records(records)[0]["peak_allocated_gib_per_rank"].pop()
    invalid_runs.append(
        ("wrong-memory-rank-count", records, r"(?i)peak_allocated|rank|world.size")
    )

    for name, records, pattern in invalid_runs:
        path = _write_probe_records(tmp_path / f"{name}.jsonl", records)
        with pytest.raises(ValueError, match=pattern):
            mod.summarize_probe_files(
                [path],
                warmup_steps=0,
                output_dir=tmp_path / name,
            )

    existing = tmp_path / "existing.jsonl"
    original = b'{"event":"preserve-me","value":42}\n'
    existing.write_bytes(original)

    def forbidden_dispatch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        pytest.fail("A non-empty single-rank probe file must block dispatch")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "set_device", lambda device: None)
        patch.setenv("WORLD_SIZE", "1")
        patch.setattr(mod.runpy, "run_path", forbidden_dispatch)
        with pytest.raises(FileExistsError):
            mod._run(existing, overwrite=False, swift_args=["--max_steps", "1"])

    assert existing.read_bytes() == original


def test_alignment_cli_and_engine_config(
    alignment: ModuleType,
) -> None:
    mod = alignment
    base = ["--model", "/tmp/ling-tiny", "--dataset", "/tmp/science.jsonl"]
    args = mod.parse_args([*base, "--seq-len", "64", "--sample-index", "0"])
    assert args.seq_len == 64
    assert args.sample_index == 0
    assert args.min_len == 128

    with pytest.raises(SystemExit) as exc:
        mod.parse_args([*base, "--seq-len", "64"])
    assert exc.value.code == 2

    args = mod.parse_args(
        [
            *base,
            "--seq-len",
            "64",
            "--sample-index",
            "0",
            "--no-loss-chunk",
            "--loss-chunk-size",
            "-1",
        ]
    )
    cfg = mod._build_alignment_engine_config(args)
    _assert_engine_enums(cfg)
    assert cfg.loss_chunk.enabled is False
    assert cfg.loss_chunk.chunk_size == 1024
    assert cfg.loss_chunk.chunk_size != args.loss_chunk_size

    args = mod.parse_args([*base, "--loss-chunk-size", "256"])
    cfg = mod._build_alignment_engine_config(args)
    _assert_engine_enums(cfg)
    assert cfg.loss_chunk.enabled is True
    assert cfg.loss_chunk.chunk_size == 256

    assert mod.parse_args([*base, "--seed", "0"]).seed == 0
    for invalid_seed in (-1, (1 << 64) - 1, 1 << 64):
        with pytest.raises(SystemExit) as exc:
            mod.parse_args([*base, "--seed", str(invalid_seed)])
        assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc:
        mod.parse_args([*base, "--loss-chunk-size", "0"])
    assert exc.value.code == 2


def _make_checkpoint_weight_map(shard_name: str) -> dict[str, str]:
    weights = {
        "model.embed_tokens.weight": shard_name,
        "model.norm.weight": shard_name,
        "lm_head.weight": shard_name,
    }

    for layer_idx in range(NUM_DECODER_LAYERS):
        prefix = f"model.layers.{layer_idx}"
        weights[f"{prefix}.input_layernorm.weight"] = shard_name
        weights[f"{prefix}.post_attention_layernorm.weight"] = shard_name

        if layer_idx in MLA_LAYERS:
            for projection in (
                "q_a_proj",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_b_proj",
                "o_proj",
            ):
                weights[f"{prefix}.attention.{projection}.weight"] = shard_name
        else:
            for projection in (
                "q_proj",
                "k_proj",
                "v_proj",
                "q_conv1d",
                "k_conv1d",
                "v_conv1d",
                "o_proj",
            ):
                weights[f"{prefix}.attention.{projection}.weight"] = shard_name
            weights[f"{prefix}.attention.A_log"] = shard_name
            weights[f"{prefix}.attention.dt_bias"] = shard_name

        if layer_idx == 0:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                weights[f"{prefix}.mlp.{projection}.weight"] = shard_name
        else:
            weights[f"{prefix}.mlp.gate.weight"] = shard_name
            for projection in ("gate_proj", "up_proj", "down_proj"):
                weights[f"{prefix}.mlp.experts.0.{projection}.weight"] = shard_name

    return weights


def _write_checkpoint_index(
    model_path: Path,
    weight_map: dict[str, str],
) -> None:
    index = {
        "metadata": {"total_size": 1},
        "weight_map": weight_map,
    }
    (model_path / "model.safetensors.index.json").write_text(
        json.dumps(index),
        encoding="utf-8",
    )


def _valid_batch_report() -> Record:
    return {
        "clean_thinking_exact_jinja_match": True,
        "clean_thinking_masking_ok": True,
        "non_thinking_exact_jinja_match": True,
        "non_thinking_empty_think_masked": True,
        "multi_turn_masking_ok": True,
        "selected_sample_masking_ok": True,
        "packed_boundary_check_ok": True,
        "exact_jinja_match_after_post_think_newline_norm": True,
        "num_supervised_next_tokens": 3,
        "sample_index": 0,
        "sample_sha256": "0" * 64,
        "seq_len": 8,
    }


def test_alignment_check_config_and_weights_fixture(
    alignment: ModuleType,
    tmp_path: Path,
) -> None:
    mod = alignment
    model_path = tmp_path / "Ling-3.0-tiny"
    model_path.mkdir()

    config = _ling_tiny_config().to_dict()
    config["architectures"] = ["BailingMoeV3ForCausalLM"]
    (model_path / "config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    shard_name = "model-00001-of-00001.safetensors"
    shard = model_path / shard_name
    shard.write_bytes(b"fixture-shard")
    valid_weights = _make_checkpoint_weight_map(shard_name)
    _write_checkpoint_index(model_path, valid_weights)

    cfg_report = mod.check_config_and_weights(str(model_path))
    assert cfg_report["mla_layer_indices"] == MLA_LAYERS
    assert cfg_report["num_mtp_weight_keys"] == 0
    assert cfg_report["missing_shard_files"] == []
    mod.validate_preflight(cfg_report, _valid_batch_report())

    for selected_masking in (False, None):
        batch_report = _valid_batch_report()
        if selected_masking is None:
            del batch_report["selected_sample_masking_ok"]
        else:
            batch_report["selected_sample_masking_ok"] = selected_masking

        with pytest.raises(
            (ValueError, RuntimeError),
            match=r"(?i)selected|masking",
        ):
            mod.validate_preflight(cfg_report, batch_report)

    no_mla_keys = {
        key: shard_name
        for key in valid_weights
        if not re.match(
            r"model\.layers\.(3|7|11|15|19|23)\.attention\.",
            key,
        )
    }
    missing_layer = {
        key: shard_name
        for key in valid_weights
        if not key.startswith("model.layers.8.")
    }
    missing_kv_b = valid_weights.copy()
    del missing_kv_b["model.layers.7.attention.kv_b_proj.weight"]

    missing_kv_a = valid_weights.copy()
    del missing_kv_a["model.layers.11.attention.kv_a_proj_with_mqa.weight"]

    unexpected_mtp = valid_weights.copy()
    unexpected_mtp["model.layers.24.enorm.weight"] = shard_name

    for weights, pattern in (
        (no_mla_keys, r"(?i)mla|attention"),
        (missing_layer, r"(?i)decoder|layer|missing"),
        (missing_kv_b, r"(?i)kv_b_proj|mla"),
        (missing_kv_a, r"(?i)kv_a_proj_with_mqa|mla"),
        (unexpected_mtp, r"(?i)mtp|nextn"),
    ):
        _write_checkpoint_index(model_path, weights)
        with pytest.raises((ValueError, RuntimeError), match=pattern):
            invalid_report = mod.check_config_and_weights(str(model_path))
            mod.validate_preflight(invalid_report, _valid_batch_report())

    _write_checkpoint_index(model_path, valid_weights)
    missing_shard_weights = valid_weights.copy()
    missing_shard_weights["model.embed_tokens.weight"] = "missing.safetensors"
    _write_checkpoint_index(model_path, missing_shard_weights)

    with pytest.raises(
        (ValueError, RuntimeError, FileNotFoundError),
        match=r"(?i)shard|missing|safetensors",
    ):
        invalid_report = mod.check_config_and_weights(str(model_path))
        mod.validate_preflight(invalid_report, _valid_batch_report())

    _write_checkpoint_index(model_path, valid_weights)
    restored = mod.check_config_and_weights(str(model_path))
    mod.validate_preflight(restored, _valid_batch_report())


class _CharacterTokenizer:
    """Use a reversible code-point vocabulary for masking tests."""

    @staticmethod
    def encode(
        text: str,
        add_special_tokens: bool = False,
        **kwargs: Any,
    ) -> list[int]:
        return [ord(char) for char in text]

    @staticmethod
    def decode(
        token_ids: Sequence[int] | Tensor,
        skip_special_tokens: bool = False,
        **kwargs: Any,
    ) -> str:
        return "".join(chr(int(token)) for token in token_ids)


def _encoded_turns(
    tokenizer: _CharacterTokenizer,
    messages: Sequence[dict[str, str]],
    *,
    masked_assistant_prefix: str = "",
) -> Record:
    input_ids: list[int] = []
    labels: list[int] = []

    for message in messages:
        role = message["role"]
        prefix = tokenizer.encode(f"<{role}>\n")
        if role == "assistant":
            masked_prefix = tokenizer.encode(masked_assistant_prefix)
            supervised = tokenizer.encode(message["content"] + "<|role_end|>")
            suffix = tokenizer.encode("\n")
            input_ids.extend(prefix + masked_prefix + supervised + suffix)
            labels.extend(
                [IGNORE_INDEX] * (len(prefix) + len(masked_prefix))
                + supervised
                + [IGNORE_INDEX] * len(suffix)
            )
        else:
            content = tokenizer.encode(message["content"])
            suffix = tokenizer.encode("\n")
            input_ids.extend(prefix + content + suffix)
            labels.extend(
                [IGNORE_INDEX] * (len(prefix) + len(content) + len(suffix))
            )

    return {"input_ids": input_ids, "labels": labels}


def test_alignment_packed_boundary_and_turn_masking(
    alignment: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchturbo.adapters.msswift import inputs_bridging

    mod = alignment
    first = {
        "input_ids": [10, 11, 12, 13],
        "labels": [-100, -100, 12, 13],
    }
    second = {
        "input_ids": [20, 21, 22],
        "labels": [-100, 21, 22],
    }
    original_first = deepcopy(first)
    original_second = deepcopy(second)

    audit = mod._audit_packed_boundary(first, second)
    assert audit["packed_boundary_check_ok"] is True
    assert audit["packed_sequence_lengths"] == [4, 3]
    assert audit["packed_cu_seqlens"] == [0, 4, 7]
    assert first == original_first
    assert second == original_second

    real_bridge = inputs_bridging.bridge_packed_inputs
    boundary = len(first["input_ids"])

    for corruption in ("noop", "drop-labels", "position-ids", "input-ids"):
        observed_boundaries: list[int] = []

        def broken_bridge(
            packed_inputs: dict[str, Tensor],
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            observed_boundaries.append(
                int(packed_inputs["labels"][0, boundary].item())
            )
            if corruption == "noop":
                return packed_inputs

            result = real_bridge(packed_inputs, *args, **kwargs)
            output = result if isinstance(result, dict) else packed_inputs

            if corruption == "drop-labels":
                output["labels"].fill_(IGNORE_INDEX)
            elif corruption == "position-ids":
                output["position_ids"][0, -1] += 1
            elif corruption == "input-ids":
                output["input_ids"][0, -1] += 1

            return result

        with monkeypatch.context() as patch:
            patch.setattr(inputs_bridging, "bridge_packed_inputs", broken_bridge)
            broken_audit = mod._audit_packed_boundary(first, second)
            assert broken_audit["packed_boundary_check_ok"] is False, corruption

        assert observed_boundaries == [second["input_ids"][0]]
        assert observed_boundaries[0] != IGNORE_INDEX
        assert first == original_first
        assert second == original_second

    tokenizer = _CharacterTokenizer()
    messages = [
        {"role": "system", "content": "SYSTEM_ONLY"},
        {"role": "user", "content": "USER_ONE"},
        {
            "role": "assistant",
            "content": "<think>reasoning</think>\nANSWER_ONE",
        },
        {"role": "user", "content": "USER_TWO"},
        {"role": "assistant", "content": "ANSWER_TWO"},
    ]
    encoded = _encoded_turns(tokenizer, messages)
    assert mod._turn_masking_ok(tokenizer, encoded, messages) is True
    assert mod._turn_masking_ok(
        tokenizer,
        _encoded_turns(tokenizer, messages[1:]),
        messages[1:],
    ) is True

    for prompt in ("SYSTEM_ONLY", "USER_ONE", "USER_TWO"):
        leaked = deepcopy(encoded)
        decoded = tokenizer.decode(leaked["input_ids"])
        start = decoded.index(prompt)
        end = start + len(prompt)
        leaked["labels"][start:end] = leaked["input_ids"][start:end]
        assert mod._turn_masking_ok(tokenizer, leaked, messages) is False

    missing_answer = deepcopy(encoded)
    decoded = tokenizer.decode(missing_answer["input_ids"])
    start = decoded.index("ANSWER_TWO")
    end = start + len("ANSWER_TWO")
    missing_answer["labels"][start:end] = [IGNORE_INDEX] * (end - start)
    assert mod._turn_masking_ok(tokenizer, missing_answer, messages) is False

    empty_think_messages = [
        {"role": "user", "content": "QUESTION"},
        {"role": "assistant", "content": "ANSWER"},
    ]
    empty_think = _encoded_turns(
        tokenizer,
        empty_think_messages,
        masked_assistant_prefix="<think></think>",
    )
    assert mod._turn_masking_ok(
        tokenizer,
        empty_think,
        empty_think_messages,
        require_empty_think=True,
    ) is True

    class NonBinaryTemplate:
        def encode(self, inputs: Any, **kwargs: Any) -> Record:
            return {
                "input_ids": [10, 11, 12],
                "labels": [-100, 11, 12],
                "loss_scale": [0.0, 0.5, 1.0],
            }

    with pytest.raises(ValueError, match=r"(?i)loss.scale|binary"):
        mod._encode_messages(NonBinaryTemplate(), messages)


def _make_projection(
    rows: int,
    columns: int,
    *,
    grad_value: float | None,
) -> nn.Module:
    projection = nn.Module()
    projection.register_parameter(
        "weight",
        nn.Parameter(torch.zeros(rows, columns)),
    )
    if grad_value is not None:
        projection.weight.grad = torch.full((rows, columns), grad_value)
    return projection


def _make_upstream_expert_module() -> nn.Module:
    module = nn.Module()
    module.mlp = nn.Module()
    module.mlp.experts = nn.ModuleList()

    for expert_idx in range(2):
        expert = nn.Module()
        expert.gate_proj = _make_projection(
            3,
            2,
            grad_value=1.0 if expert_idx == 0 else None,
        )
        expert.up_proj = _make_projection(
            3,
            2,
            grad_value=2.0 if expert_idx == 0 else None,
        )
        expert.down_proj = _make_projection(
            2,
            3,
            grad_value=3.0 if expert_idx == 0 else None,
        )
        module.mlp.experts.append(expert)

    return module


@pytest.mark.parametrize("world_size", (2, 4, 8))
def test_alignment_grad_presence_and_collectors(
    alignment: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
) -> None:
    mod = alignment
    module = nn.Module()
    module.first = _make_projection(2, 2, grad_value=1.0)
    module.second = _make_projection(2, 2, grad_value=2.0)
    named_params = list(module.named_parameters())

    for presence in ("all-present", "all-missing", "partial"):
        for _, parameter in named_params:
            parameter.grad = (
                None if presence == "all-missing" else torch.ones_like(parameter)
            )

        reductions: list[Any] = []

        def fake_all_reduce(
            tensor: Tensor,
            op: Any = None,
            group: Any = None,
            async_op: bool = False,
        ) -> None:
            assert tensor.device.type == "cpu"
            if tensor.numel() == len(named_params):
                assert op in (dist.ReduceOp.MIN, dist.ReduceOp.MAX)
                reductions.append(op)
                expected = 0 if presence == "all-missing" else 1
                assert torch.equal(tensor, torch.full_like(tensor, expected))

                if presence == "partial" and op == dist.ReduceOp.MIN:
                    tensor.reshape(-1)[1] = 0
            else:
                assert tensor.numel() == 1
                assert op == dist.ReduceOp.MAX

        def fake_all_gather_object(
            output: list[Any],
            item: Any,
            group: Any = None,
        ) -> None:
            assert len(output) == world_size
            output[:] = [item for _ in range(world_size)]

        with monkeypatch.context() as patch:
            _mock_distributed(patch, world_size=world_size)
            patch.setattr(dist, "all_reduce", fake_all_reduce)
            patch.setattr(dist, "all_gather_object", fake_all_gather_object)

            if presence == "partial":
                with pytest.raises(RuntimeError, match=r"second\.weight"):
                    mod._verify_grad_presence_across_ranks(named_params, CPU)
            else:
                mod._verify_grad_presence_across_ranks(named_params, CPU)

        assert reductions.count(dist.ReduceOp.MIN) == 1
        assert reductions.count(dist.ReduceOp.MAX) == 1

    def remote_error_reduce(
        tensor: Tensor,
        op: Any = None,
        group: Any = None,
        async_op: bool = False,
    ) -> None:
        assert op == dist.ReduceOp.MAX
        tensor.fill_(1)

    def remote_error_gather(
        output: list[Any],
        item: Any,
        group: Any = None,
    ) -> None:
        assert item is None
        output[:] = [None] * world_size
        output[-1] = "remote-gradient-failure"

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=world_size)
        patch.setattr(dist, "all_reduce", remote_error_reduce)
        patch.setattr(dist, "all_gather_object", remote_error_gather)
        with pytest.raises(RuntimeError, match="remote-gradient-failure"):
            mod._sync_rank_errors(
                None,
                device=CPU,
                context="gradient collection",
            )

    dense = _make_projection(2, 3, grad_value=1.5)
    config = SimpleNamespace(
        num_experts=2,
        hidden_size=2,
        moe_intermediate_size=3,
    )
    target_names = {"weight"}

    def noop_all_reduce(
        tensor: Tensor,
        op: Any = None,
        group: Any = None,
        async_op: bool = False,
    ) -> None:
        del tensor, op, group, async_op

    def uniform_all_gather_object(
        output: list[Any],
        item: Any,
        group: Any = None,
    ) -> None:
        del group
        output[:] = [item for _ in range(world_size)]

    with monkeypatch.context() as patch:
        _mock_distributed(patch, world_size=world_size)
        patch.setattr(dist, "all_reduce", noop_all_reduce)
        patch.setattr(dist, "all_gather_object", uniform_all_gather_object)

        turbo_grads = mod._collect_torchturbo_grads(
            dense,
            config,
            target_names=target_names,
            moe_prefix="mlp.",
            device=CPU,
            rank=0,
        )
        upstream_grads, num_zero = mod._collect_upstream_grads(
            dense,
            num_experts=2,
            target_names=target_names,
            moe_prefix="mlp.",
            active_expert_ids=None,
            device=CPU,
            rank=0,
        )
        assert num_zero == 0

        for grads in (turbo_grads, upstream_grads):
            assert set(grads) == target_names
            torch.testing.assert_close(
                grads["weight"],
                torch.full((2, 3), 1.5),
                rtol=0,
                atol=0,
            )

        dense.weight.grad = None
        empty_tt = mod._collect_torchturbo_grads(
            dense,
            config,
            target_names=target_names,
            moe_prefix="mlp.",
            device=CPU,
            rank=0,
        )
        empty_ref, _ = mod._collect_upstream_grads(
            dense,
            num_experts=2,
            target_names=target_names,
            moe_prefix="mlp.",
            active_expert_ids=None,
            device=CPU,
            rank=0,
        )
        assert empty_tt == {}
        assert empty_ref == {}
        with pytest.raises(RuntimeError, match=r"(?i)coverage|missing"):
            mod.validate_gradient_coverage(empty_tt, empty_ref, target_names)

        experts = _make_upstream_expert_module()

        def collect_experts(
            active_ids: set[int] | None,
        ) -> tuple[dict[str, Tensor], int]:
            return mod._collect_upstream_grads(
                experts,
                num_experts=2,
                target_names=set(),
                moe_prefix="mlp.",
                active_expert_ids=active_ids,
                device=CPU,
                rank=0,
            )

        with pytest.raises(
            (ValueError, RuntimeError),
            match=r"(?i)active.expert|routing",
        ):
            collect_experts(None)

        grads, num_zero_experts = collect_experts({0})
        assert num_zero_experts == 1
        for name, shape, value in (
            ("mlp.experts.all_gate_proj.weight", (2, 3, 2), 1.0),
            ("mlp.experts.all_up_proj.weight", (2, 3, 2), 2.0),
            ("mlp.experts.all_down_proj.weight", (2, 2, 3), 3.0),
        ):
            assert grads[name].shape == shape
            torch.testing.assert_close(
                grads[name][0],
                torch.full(shape[1:], value),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                grads[name][1],
                torch.zeros(shape[1:]),
                rtol=0,
                atol=0,
            )

        with pytest.raises(
            (ValueError, RuntimeError),
            match=r"(?i)expert|grad",
        ):
            collect_experts({0, 1})

        experts.mlp.experts[0].gate_proj.weight.grad = None
        with pytest.raises(
            (ValueError, RuntimeError),
            match=r"(?i)gate_proj|expert|grad",
        ):
            collect_experts({0})


def _routing_router(
    *,
    score_function: str,
    pre_softmax: bool,
    num_experts: int = 4,
    topk: int = 2,
) -> SimpleNamespace:
    config = SimpleNamespace(
        moe_router_pre_softmax=pre_softmax,
        moe_router_score_function=score_function,
        moe_router_topk=topk,
        moe_router_topk_scaling_factor=1.0,
        moe_router_num_groups=None,
        moe_router_group_topk=None,
        moe_router_enable_expert_bias=False,
        moe_router_load_balancing_type="none",
        moe_expert_capacity_factor=None,
        moe_pad_expert_input_to_capacity=False,
        moe_token_drop_policy="probs",
        moe_virtual_expert_load_balance=False,
        num_moe_experts=num_experts,
        num_experts=num_experts,
    )
    return SimpleNamespace(
        config=config,
        topk=topk,
        score_function=score_function,
        expert_bias=None,
        num_experts=num_experts,
        training=False,
    )


def _make_pinned_router(
    mod: ModuleType,
    indices: Tensor,
    weights: Tensor,
    *,
    num_experts_per_tok: int = 2,
    num_experts: int = 4,
) -> tuple[Any, set[int], list[float]]:
    pinned_layers_hit: set[int] = set()
    probability_diffs: list[float] = []
    routing = mod._make_pinned_routing(
        layer_idx=3,
        reference_indices=indices,
        reference_weights=weights,
        pinned_layers_hit=pinned_layers_hit,
        probability_diffs=probability_diffs,
        num_experts_per_tok=num_experts_per_tok,
        num_experts=num_experts,
    )
    return routing, pinned_layers_hit, probability_diffs


def test_alignment_moe_unpack_values_and_pinned_routing(
    alignment: ModuleType,
) -> None:
    mod = alignment
    num_experts = 2
    hidden_size = 2
    intermediate_size = 3

    gates = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    ups = torch.arange(100, 112, dtype=torch.float32).reshape(2, 3, 2)
    downs = torch.arange(200, 212, dtype=torch.float32).reshape(2, 2, 3)

    fc1 = (
        torch.cat((gates, ups), dim=1)
        .transpose(1, 2)
        .contiguous()
        .reshape(num_experts * hidden_size, 2 * intermediate_size)
    )
    fc2 = (
        downs.transpose(1, 2)
        .contiguous()
        .reshape(num_experts * intermediate_size, hidden_size)
    )

    def unpack(weight1: Tensor, weight2: Tensor) -> dict[str, Tensor]:
        return mod._unpack_torchturbo_moe_grads(
            weight1,
            weight2,
            num_experts=num_experts,
            hidden_size=hidden_size,
            moe_intermediate_size=intermediate_size,
            expert_prefix="mlp.experts.",
        )

    unpacked = unpack(fc1, fc2)
    for name, expected in (
        ("mlp.experts.all_gate_proj.weight", gates),
        ("mlp.experts.all_up_proj.weight", ups),
        ("mlp.experts.all_down_proj.weight", downs),
    ):
        torch.testing.assert_close(unpacked[name], expected, rtol=0, atol=0)

    with pytest.raises(ValueError, match=r"(?i)fc2|shape"):
        unpack(fc1, fc2[:-1])
    with pytest.raises(ValueError, match=r"(?i)fc1|shape"):
        unpack(fc1[:-1], fc2)

    logits = torch.tensor(
        [
            [4.0, 2.0, -1.0, -3.0],
            [-2.0, -1.0, 3.0, 1.0],
            [0.5, 3.5, 1.5, -0.5],
        ],
        dtype=torch.float32,
    )
    forced_indices = torch.tensor(
        [[2, 3], [0, 1], [3, 0]],
        dtype=torch.long,
    )
    natural_indices = logits.topk(2, dim=-1).indices
    assert not torch.equal(forced_indices, natural_indices)
    assert not torch.isin(forced_indices[0], natural_indices[0]).any()

    forced_weights = torch.softmax(
        logits.gather(1, forced_indices),
        dim=-1,
    )
    routing, hits, diffs = _make_pinned_router(
        mod,
        forced_indices,
        forced_weights,
    )
    router = _routing_router(score_function="softmax", pre_softmax=False)
    probs, routing_map, actual_indices = routing(router, logits)

    torch.testing.assert_close(
        actual_indices,
        forced_indices.sort(dim=-1).values,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        probs.gather(1, forced_indices),
        forced_weights,
        rtol=1e-6,
        atol=1e-7,
    )
    assert bool(routing_map.gather(1, forced_indices).all().item())
    assert int(routing_map.sum().item()) == forced_indices.numel()
    assert hits == {3}
    assert len(diffs) == 1
    assert float(diffs[0].item()) == pytest.approx(0.0, abs=1e-7)

    for score_function in ("sigmoid", "softmax"):
        for pre_softmax in (False, True):
            reference_weights, reference_indices, _ = topk_softmax_with_capacity(
                logits,
                topk=2,
                use_pre_softmax=pre_softmax,
                score_function=score_function,
                scaling_factor=1.0,
                compact_output=True,
            )
            assert reference_weights.shape == (3, 2)
            assert reference_indices.shape == (3, 2)

            router = _routing_router(
                score_function=score_function,
                pre_softmax=pre_softmax,
            )
            routing, hits, diffs = _make_pinned_router(
                mod,
                reference_indices,
                reference_weights,
            )
            probs, routing_map, actual_indices = routing(router, logits)

            torch.testing.assert_close(
                actual_indices,
                reference_indices.sort(dim=-1).values,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                probs.gather(1, reference_indices),
                reference_weights,
                rtol=1e-6,
                atol=1e-7,
            )
            assert bool(routing_map.gather(1, reference_indices).all().item())
            assert hits == {3}
            assert len(diffs) == 1
            diff_val = float(diffs[0].item())
            assert math.isfinite(diff_val)
            assert diff_val == pytest.approx(0.0, abs=1e-6)

    duplicate = forced_indices.clone()
    duplicate[0, 1] = duplicate[0, 0]
    negative = forced_indices.clone()
    negative[0, 0] = -1
    out_of_range = forced_indices.clone()
    out_of_range[1, 0] = 4

    invalid_cases: list[tuple[Tensor, Tensor, int, str]] = [
        (
            forced_indices.flatten(),
            forced_weights.flatten(),
            2,
            r"(?i)2d|dimension|shape",
        ),
        (
            forced_indices,
            forced_weights[:, :1],
            2,
            r"(?i)shape|weight",
        ),
        (
            forced_indices,
            forced_weights,
            3,
            r"(?i)top.?k|num_experts_per_tok",
        ),
        (duplicate, forced_weights, 2, r"(?i)duplicate|unique"),
        (negative, forced_weights, 2, r"(?i)range|bounds|expert|negative"),
        (out_of_range, forced_weights, 2, r"(?i)range|bounds|expert"),
    ]

    for dtype in (torch.float32, torch.bool, torch.complex64):
        invalid_cases.append(
            (
                forced_indices.to(dtype),
                forced_weights,
                2,
                r"(?i)integer|dtype|indices",
            )
        )
        with pytest.raises(
            (TypeError, ValueError),
            match=r"(?i)integer|dtype|indices",
        ):
            mod._capture_routing_indices(
                forced_indices.to(dtype),
                name="test-routing-indices",
            )

    captured = mod._capture_routing_indices(
        forced_indices.to(torch.int32),
        name="test-routing-indices",
    )
    assert captured.dtype == torch.long
    torch.testing.assert_close(captured, forced_indices, rtol=0, atol=0)

    for value in (float("nan"), float("inf"), float("-inf")):
        invalid_weights = forced_weights.clone()
        invalid_weights[0, 0] = value
        invalid_cases.append(
            (
                forced_indices,
                invalid_weights,
                2,
                r"(?i)finite|weight|nan|inf",
            )
        )

    for indices, weights, expected_topk, pattern in invalid_cases:
        with pytest.raises(
            (TypeError, ValueError, FloatingPointError),
            match=pattern,
        ):
            bad_routing, _, _ = _make_pinned_router(
                mod,
                indices,
                weights,
                num_experts_per_tok=expected_topk,
            )
            bad_routing(router, logits)


def _make_alignment_report() -> Record:
    """Build a numerically consistent report with three isolated layers."""
    full_cov = {
        "num_expected": 3,
        "num_compared": 3,
        "missing_tt": [],
        "missing_ref": [],
    }
    sample_row = {
        "parameter": "model.layers.0.input_layernorm.weight",
        "shape": [1536],
        "ref_l2": 1.0,
        "tt_l2": 1.01,
        "diff_l2": 0.01,
        "max_abs_diff": 0.001,
        "rel_l2": 0.01,
        "ref_is_zero": False,
        "within_5pct": True,
    }
    pinned = {
        "loss_torchturbo": 2.005,
        "loss_rel_err": 0.0025,
        "loss_within_1pct": True,
        "median_grad_rel_l2": 0.0625,
        "max_grad_rel_l2": 0.125,
        "num_grads_within_5pct": 2,
        "max_pinned_prob_abs_diff": 0.0001,
        "all_moe_layers_pinned": True,
        "pinned_layers_hit": list(range(1, NUM_DECODER_LAYERS)),
        "grad_coverage": full_cov.copy(),
        "gradient_comparisons": [sample_row.copy()],
    }
    layer_types = {0: "KDA+Dense", 1: "KDA+MoE", 3: "MLA+MoE"}
    isolated_layers = [
        {
            "layer_index": layer_idx,
            "layer_type": layer_types[layer_idx],
            "output_rel_l2": 0.0125,
            "input_grad_rel_l2": 0.025,
            "worst_rank_output_rel_l2": 0.0125,
            "worst_rank_input_grad_rel_l2": 0.025,
            "median_grad_rel_l2": 0.0125,
            "max_grad_rel_l2": 0.03125,
            "max_overall_rel_l2": 0.03125,
            "all_within_5pct": True,
            "grad_coverage": full_cov.copy(),
            "comparisons": [sample_row.copy()],
            "routing_flip_stats": None,
        }
        for layer_idx in (0, 1, 3)
    ]
    return {
        "world_size": 2,
        "gpu_name": "NVIDIA A100-PCIE-40GB",
        "gpu_memory_gib": 39.5,
        "torch_version": "2.10.0",
        "cuda_version": "12.8",
        "torchturbo_commit": "0" * 40,
        "tt_config": str(CUDA_YAML),
        "ep_size": 1,
        "cpu_offload": "none",
        "loss_chunk_enabled": True,
        "loss_chunk_size": 1024,
        "mtp_enabled": False,
        "moe_aux_loss_coeff": 0.0,
        "moe_z_loss_coeff": 2.9e-6,
        "resolved_ops": {"kda": "fla"},
        "provenance": {"working_tree_dirty": False},
        "template_audit": _valid_batch_report(),
        "loss_ref": 2.0,
        "loss_torchturbo": 2.01,
        "loss_rel_err": 0.005,
        "loss_within_1pct": True,
        "median_grad_rel_l2": 0.0625,
        "max_grad_rel_l2": 0.125,
        "grad_coverage": full_cov.copy(),
        "gradient_comparisons": [sample_row.copy()],
        "free_routing_flip_summary": {
            "num_moe_layers": 23,
            "mean_token_flip_rate": 0.125,
            "max_token_flip_rate": 0.25,
            "mean_slot_mismatch_rate": 0.05,
            "per_layer": [
                {
                    "layer_index": 1,
                    "num_tokens": 8,
                    "topk": 8,
                    "num_flipped_tokens": 1,
                    "num_mismatched_slots": 1,
                    "num_total_slots": 64,
                    "token_flip_rate": 0.125,
                    "slot_mismatch_rate": 1 / 64,
                }
            ],
        },
        "pinned_routing_e2e": pinned,
        "isolated_layers": isolated_layers,
    }


def _assert_alignment_rejected(mod: ModuleType, report: Record) -> None:
    passed, reasons = mod.evaluate_alignment_acceptance(report)
    assert passed is False, reasons
    assert reasons


def test_alignment_grad_report_flip_stats_acceptance_and_markdown(
    alignment: ModuleType,
) -> None:
    mod = alignment
    assert mod.PINNED_E2E_MAX_MEDIAN_GRAD_REL_L2 == pytest.approx(0.10)
    assert mod.PINNED_E2E_MAX_GRAD_REL_L2 == pytest.approx(0.15)

    reference_indices = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    actual_indices = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    flips = mod._compute_routing_flip_stats(reference_indices, actual_indices)
    assert flips["num_mismatched_slots"] == 1
    assert flips["slot_mismatch_rate"] == pytest.approx(0.25)

    reordered = mod._compute_routing_flip_stats(
        reference_indices,
        torch.tensor([[3, 2, 1, 0]], dtype=torch.long),
    )
    assert reordered["num_mismatched_slots"] == 0
    assert reordered["slot_mismatch_rate"] == 0.0

    for dtype in (torch.float32, torch.bool, torch.complex64):
        for invalid_side in ("reference", "actual"):
            reference = reference_indices.clone()
            actual = actual_indices.clone()

            if invalid_side == "reference":
                reference = reference.to(dtype)
            else:
                actual = actual.to(dtype)

            with pytest.raises(
                (TypeError, ValueError),
                match=r"(?i)integer|dtype|indices",
            ):
                mod._compute_routing_flip_stats(reference, actual)

    reference_grads = {
        "gate": torch.tensor([3.0, 4.0]),
        "up": torch.tensor([8.0]),
        "down": torch.tensor([16.0]),
    }
    actual_grads = {
        "gate": torch.tensor([3.0, 4.0]),
        "up": torch.tensor([8.5]),
        "down": torch.tensor([18.0]),
    }
    rows, max_rel_l2, coverage = mod._compute_grad_report(
        actual_grads,
        reference_grads,
    )
    median_rel_l2 = statistics.median(row["rel_l2"] for row in rows)
    assert median_rel_l2 == pytest.approx(0.0625)
    assert max_rel_l2 == pytest.approx(0.125)
    assert coverage["num_compared"] == 3

    # Subtracting these values in FP32 would overflow before the norm.
    extreme = torch.tensor([2.0e38], dtype=torch.float32)
    _, extreme_max, _ = mod._compute_grad_report(
        {"extreme": -extreme},
        {"extreme": extreme},
    )
    assert math.isfinite(extreme_max)
    assert extreme_max == pytest.approx(2.0)

    # Preserve differences smaller than the FP32 spacing around 1.0.
    epsilon = 2.0**-40
    _, precise_max, _ = mod._compute_grad_report(
        {"precise": torch.tensor([1.0 + epsilon], dtype=torch.float64)},
        {"precise": torch.tensor([1.0], dtype=torch.float64)},
    )
    assert precise_max == pytest.approx(
        epsilon / (1.0 + mod.EPS),
        rel=1e-12,
        abs=0.0,
    )

    with pytest.raises(ValueError, match=r"(?i)empty|numel|zero"):
        mod._compute_grad_report(
            {"empty": torch.empty(0)},
            {"empty": torch.empty(0)},
        )

    with pytest.raises(ValueError, match=r"(?i)shape|size"):
        mod._compute_grad_report(
            {"weight": torch.ones(3)},
            {"weight": torch.ones(2)},
        )

    for actual, reference in (
        ({"a": torch.ones(1)}, {"a": torch.ones(1), "b": torch.ones(1)}),
        ({"a": torch.ones(1), "b": torch.ones(1)}, {"a": torch.ones(1)}),
    ):
        with pytest.raises(
            (KeyError, ValueError, RuntimeError),
            match=r"(?i)key|missing|unexpected|mismatch|b",
        ):
            mod._compute_grad_report(actual, reference)

    for value in (float("nan"), float("inf"), float("-inf")):
        for invalid_side in ("reference", "actual"):
            reference = torch.tensor([1.0, 2.0])
            actual = torch.tensor([1.0, 2.0])
            if invalid_side == "reference":
                reference[1] = value
            else:
                actual[1] = value

            with pytest.raises(
                (FloatingPointError, ValueError),
                match=r"(?i)finite|nan|inf",
            ):
                mod._compute_grad_report(
                    {"weight": actual},
                    {"weight": reference},
                )

    zero_rows, _, _ = mod._compute_grad_report(
        {"weight": torch.ones(2)},
        {"weight": torch.zeros(2)},
    )
    assert zero_rows[0]["ref_is_zero"] is True
    assert zero_rows[0]["rel_l2"] == pytest.approx(math.sqrt(2.0) / mod.EPS)

    report = _make_alignment_report()
    passed, reasons = mod.evaluate_alignment_acceptance(report)
    assert passed is True, reasons
    report["acceptance"] = {"passed": passed, "reasons": reasons}

    markdown = mod._format_alignment_markdown(report)
    assert "MoE Routing Disagreement" in markdown
    assert "MoE Flip Attribution" not in markdown

    # Cached acceptance flags must never override raw loss values.
    invalid = _make_alignment_report()
    invalid["loss_torchturbo"] = 10.0 * invalid["loss_ref"]
    invalid["loss_within_1pct"] = True
    invalid["loss_rel_err"] = 0.0
    _assert_alignment_rejected(mod, invalid)

    invalid = _make_alignment_report()
    invalid["pinned_routing_e2e"]["loss_torchturbo"] = 10.0 * invalid["loss_ref"]
    invalid["pinned_routing_e2e"]["loss_within_1pct"] = True
    invalid["pinned_routing_e2e"]["loss_rel_err"] = 0.0
    _assert_alignment_rejected(mod, invalid)

    for value in (float("nan"), float("inf")):
        for field in ("loss_ref", "loss_torchturbo"):
            invalid = _make_alignment_report()
            invalid[field] = value
            _assert_alignment_rejected(mod, invalid)

        invalid = _make_alignment_report()
        invalid["pinned_routing_e2e"]["loss_torchturbo"] = value
        _assert_alignment_rejected(mod, invalid)

    # A uniform 2x backward scaling error has relative L2 equal to 1.
    invalid = _make_alignment_report()
    pinned = invalid["pinned_routing_e2e"]
    pinned["median_grad_rel_l2"] = 1.0
    pinned["max_grad_rel_l2"] = 1.0
    _assert_alignment_rejected(mod, invalid)

    for field, value in (
        ("median_grad_rel_l2", 0.11),
        ("max_grad_rel_l2", 0.20),
        ("median_grad_rel_l2", float("nan")),
        ("max_grad_rel_l2", float("inf")),
        ("max_pinned_prob_abs_diff", float("nan")),
        ("max_pinned_prob_abs_diff", float("inf")),
        ("max_pinned_prob_abs_diff", float("-inf")),
        ("all_moe_layers_pinned", False),
    ):
        invalid = _make_alignment_report()
        invalid["pinned_routing_e2e"][field] = value
        _assert_alignment_rejected(mod, invalid)

    for field in (
        "output_rel_l2",
        "input_grad_rel_l2",
        "worst_rank_output_rel_l2",
        "worst_rank_input_grad_rel_l2",
        "max_overall_rel_l2",
    ):
        for value in (0.0501, float("nan"), float("inf")):
            invalid = _make_alignment_report()
            invalid["isolated_layers"][1][field] = value
            _assert_alignment_rejected(mod, invalid)

    for invalid_index in ("3", 3.0, True, None):
        invalid = _make_alignment_report()
        invalid["isolated_layers"][2]["layer_index"] = invalid_index
        _assert_alignment_rejected(mod, invalid)

    invalid = _make_alignment_report()
    invalid["isolated_layers"].pop()
    _assert_alignment_rejected(mod, invalid)

    invalid = _make_alignment_report()
    invalid["isolated_layers"].append(deepcopy(invalid["isolated_layers"][-1]))
    _assert_alignment_rejected(mod, invalid)

    invalid = _make_alignment_report()
    invalid["isolated_layers"][2]["layer_index"] = 1
    _assert_alignment_rejected(mod, invalid)

    # The documented limits are inclusive.
    boundary = _make_alignment_report()
    pinned = boundary["pinned_routing_e2e"]
    pinned["median_grad_rel_l2"] = 0.10
    pinned["max_grad_rel_l2"] = 0.15

    for layer in boundary["isolated_layers"]:
        layer["output_rel_l2"] = 0.05
        layer["input_grad_rel_l2"] = 0.05
        layer["worst_rank_output_rel_l2"] = 0.05
        layer["worst_rank_input_grad_rel_l2"] = 0.05
        layer["max_overall_rel_l2"] = 0.05

    boundary_passed, boundary_reasons = mod.evaluate_alignment_acceptance(
        boundary
    )
    assert boundary_passed is True, boundary_reasons
