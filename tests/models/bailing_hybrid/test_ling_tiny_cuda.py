"""Regression tests for Ling-3.0-tiny CUDA SFT support."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn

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
from torchturbo.ops.providers.native.causal_conv1d import FlaCausalConv1d
from torchturbo.utils.fla_utils import (
    import_fla_causal_conv1d,
    import_fla_rms_norm_gated,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CUDA_SCRIPT = REPO_ROOT / "scripts/runs/bailing_v3/swift_sft_cuda.sh"
CUDA_YAML = REPO_ROOT / "scripts/runs/bailing_v3/sft_cuda.yaml"
BASELINE_SCRIPT = REPO_ROOT / "scripts/runs/bailing_v3/measure_cuda_baseline.py"
ALIGNMENT_SCRIPT = REPO_ROOT / "scripts/runs/bailing_v3/verify_cuda_alignment.py"


def _load_script_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ling_tiny_config(**overrides) -> BailingMoeV3Config:
    """Build a BailingMoeV3Config matching inclusionAI/Ling-3.0-tiny."""
    defaults = dict(
        vocab_size=157184,
        hidden_size=1536,
        intermediate_size=4608,
        num_hidden_layers=24,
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
    """Reset candidate fla modules in sys.modules for deterministic import tests."""
    monkeypatch.setitem(sys.modules, "fla", SimpleNamespace(__path__=[]))
    monkeypatch.setitem(sys.modules, "fla.modules", SimpleNamespace(__path__=[]))
    monkeypatch.setitem(sys.modules, "fla.modules.norm", SimpleNamespace(__path__=[]))
    for name in (
        "fla.modules.convolution",
        "fla.modules.causal_conv1d",
        "fla.modules.fused_norm_gate",
        "fla.modules.norm.fused_norm_gate",
    ):
        monkeypatch.setitem(sys.modules, name, None)


def test_ling_tiny_config_hybrid_layer_layout_and_zero_mtp(monkeypatch):
    # TurboBailingMoeV3ForCausalLM._pre_init_patches mutates BailingMoeV3RMSNorm.forward;
    # keep the patch scoped to this test so later unit tests stay hermetic.
    monkeypatch.setattr(BailingMoeV3RMSNorm, "forward", BailingMoeV3RMSNorm.forward)
    config = _ling_tiny_config()
    with torch.device("meta"):
        model = TurboBailingMoeV3ForCausalLM(config)

    assert len(model.model.layers) == 24
    mla_indices = [
        idx
        for idx, layer in enumerate(model.model.layers)
        if layer.attention_layer_type == "attention"
    ]
    kda_indices = [
        idx
        for idx, layer in enumerate(model.model.layers)
        if layer.attention_layer_type == "linear_attention"
    ]
    assert mla_indices == [3, 7, 11, 15, 19, 23]
    assert len(kda_indices) == 18
    assert isinstance(model.model.layers[0].mlp, BailingMoeV3MLP)
    assert isinstance(model.model.layers[1].mlp, BailingMoeV3SparseMoeBlock)
    assert len(model.model.layers[1].mlp.experts) == 128
    assert model.num_nextn_predict_layers == 0


@pytest.mark.parametrize(
    ("num_mtp_in_ckpt", "engine_mtp_enabled", "expected_mtp_layers"),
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
    expected_mtp_layers: int,
):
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
        assert config.num_nextn_predict_layers == expected_mtp_layers
        assert config._attn_implementation == "flash_attention_2"


@pytest.mark.parametrize(
    "module_path",
    [
        "fla.modules.convolution",
        "fla.modules.causal_conv1d",
    ],
)
def test_fla_causal_conv1d_supports_old_and_new_fla_layouts(monkeypatch, module_path):
    calls = []

    def fake_conv(**kwargs):
        calls.append(kwargs)
        return kwargs["x"], None

    _block_fla_modules(monkeypatch)
    monkeypatch.setitem(sys.modules, module_path, SimpleNamespace(causal_conv1d=fake_conv))

    provider = FlaCausalConv1d()
    assert provider.available() is True

    x = torch.randn(1, 4, 2)
    w = torch.randn(2, 3)
    out, state = provider(x=x, weight=w, activation="silu")
    assert out is x
    assert state is None
    assert len(calls) == 1
    assert calls[0]["activation"] == "silu"


def test_fla_utils_precedence_fallthrough_and_error_propagation(monkeypatch):
    def legacy_conv(**kwargs):
        return ("legacy", kwargs)

    def new_conv(**kwargs):
        return ("new", kwargs)

    def legacy_norm(*args, **kwargs):
        return ("legacy_norm", args, kwargs)

    def new_norm(*args, **kwargs):
        return ("new_norm", args, kwargs)

    # 1. Legacy layout takes precedence when both layouts exist.
    _block_fla_modules(monkeypatch)
    monkeypatch.setitem(
        sys.modules, "fla.modules.convolution", SimpleNamespace(causal_conv1d=legacy_conv)
    )
    monkeypatch.setitem(
        sys.modules, "fla.modules.causal_conv1d", SimpleNamespace(causal_conv1d=new_conv)
    )
    monkeypatch.setitem(
        sys.modules, "fla.modules.fused_norm_gate", SimpleNamespace(rms_norm_gated=legacy_norm)
    )
    monkeypatch.setitem(
        sys.modules, "fla.modules.norm.fused_norm_gate", SimpleNamespace(rms_norm_gated=new_norm)
    )
    assert import_fla_causal_conv1d() is legacy_conv
    assert import_fla_rms_norm_gated() is legacy_norm

    # 2. Legacy module missing the target symbol falls through to the new layout.
    monkeypatch.setitem(sys.modules, "fla.modules.convolution", SimpleNamespace())
    assert import_fla_causal_conv1d() is new_conv

    # 3. Explicit None test stubs match Python from-import semantics while available() stays False.
    monkeypatch.setitem(
        sys.modules, "fla.modules.convolution", SimpleNamespace(causal_conv1d=None)
    )
    assert import_fla_causal_conv1d() is None
    assert FlaCausalConv1d().available() is False

    # 4. Unavailable layouts honor optional=True vs optional=False.
    _block_fla_modules(monkeypatch)
    assert import_fla_causal_conv1d(optional=True) is None
    assert import_fla_rms_norm_gated(optional=True) is None
    with pytest.raises(ImportError, match="causal_conv1d"):
        import_fla_causal_conv1d()
    with pytest.raises(ImportError, match="rms_norm_gated"):
        import_fla_rms_norm_gated()

    # 5. Internal dependency ModuleNotFoundError inside a candidate must propagate.
    def failing_import(name: str):
        if name == "fla.modules.convolution":
            err = ModuleNotFoundError("No module named 'triton_internal'")
            err.name = "triton_internal"
            raise err
        raise AssertionError(f"Should not fall through after internal error, tried {name}")

    monkeypatch.setattr(importlib, "import_module", failing_import)
    with pytest.raises(ModuleNotFoundError, match="triton_internal"):
        import_fla_causal_conv1d(optional=True)


@pytest.mark.parametrize(
    "module_path",
    [
        "fla.modules.fused_norm_gate",
        "fla.modules.norm.fused_norm_gate",
    ],
)
def test_patch_kda_forward_supports_old_and_new_fla_norm_layouts(monkeypatch, module_path):
    gated_calls = []

    def gated_norm(x, g, weight, bias, activation, **kwargs):
        gated_calls.append((activation, kwargs["eps"]))
        return x

    def fake_conv(**kwargs):
        return kwargs["x"], None

    def fake_kda(**kwargs):
        return kwargs["v"].unflatten(-1, (kwargs["beta"].shape[-1], -1)), None

    monkeypatch.setattr(
        turbo_ops,
        "ops",
        SimpleNamespace(causal_conv1d=fake_conv, kda=fake_kda),
    )
    _block_fla_modules(monkeypatch)
    monkeypatch.setitem(sys.modules, module_path, SimpleNamespace(rms_norm_gated=gated_norm))

    class DummyKDA(nn.Module):
        def forward(self, x):
            return x

    module = DummyKDA()
    module.mode = "chunk"
    module.no_kda_lora = True
    module.num_heads = 2
    module.head_dim = module.head_k_dim = 2
    module.q_proj = module.k_proj = module.v_proj = nn.Identity()
    module.f_proj = module.g_proj = nn.Identity()
    module.b_proj = nn.Linear(4, 2, bias=False)
    module.q_conv1d = module.k_conv1d = module.v_conv1d = SimpleNamespace(
        weight=torch.ones(4, 1, 2), bias=None, activation="silu"
    )
    module.A_log = torch.zeros(2)
    module.dt_bias = torch.zeros(4)
    module.safe_gate = True
    module.lower_bound = -5.0
    module.o_norm = RMSNormGated(2, eps=1e-6, activation="sigmoid")
    module.o_proj = nn.Identity()

    attention.patch_kda_forward(DummyKDA, None, 1, 0)
    out, _, _ = module(torch.ones(1, 4, 4), cu_seqlens=torch.tensor([0, 4], dtype=torch.int32))
    assert out.shape == (1, 4, 4)
    assert gated_calls == [("sigmoid", 1e-6)]


def test_qwen3_5_modules_use_shared_fla_causal_conv1d_helper():
    for rel_path in (
        "src/torchturbo/models/qwen3_5/modeling_qwen3_5.py",
        "src/torchturbo/models/qwen3_5_moe/modeling_qwen3_5_moe.py",
    ):
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "from torchturbo.utils.fla_utils import import_fla_causal_conv1d" in source
        assert "fla_causal_conv1d = import_fla_causal_conv1d()" in source
        assert "from fla.modules.convolution import causal_conv1d" not in source


def test_sft_cuda_yaml_loads_and_matches_tiny_defaults():
    tt_args, remaining = parse_torchturbo_args(["--tt_config", str(CUDA_YAML)])
    assert remaining == []
    cfg = build_from_args(tt_args)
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


def test_swift_sft_cuda_script_contract_and_behavior(tmp_path):
    script_bytes = CUDA_SCRIPT.read_bytes()
    assert b"\r\n" not in script_bytes
    script_text = script_bytes.decode("utf-8")

    # No Ascend/HCCL environment assumptions in the CUDA script.
    for forbidden in ("Ascend", "HCCL_", "NPUS_PER_NODE", "PYTORCH_NPU_ALLOC_CONF"):
        assert forbidden not in script_text

    # Required user-overridable variables and ms-swift Bailing V3 flags.
    for required in (
        "MODEL=",
        "DATASET=",
        "OUTPUT_DIR=",
        "GPUS_PER_NODE=",
        "SEQ_LEN=",
        "TT_CONFIG=",
        "RESUME_FROM_CHECKPOINT=",
        "PROBE_FILE=",
        "--model_type turbo_bailing_hybrid",
        "--template ling_v3",
        "--add_non_thinking_prefix true",
        "--loss_scale ignore_empty_think",
        "--bf16 true",
    ):
        assert required in script_text

    bash_bin = shutil.which("bash")
    if bash_bin is None or os.name == "nt":
        return

    syntax = subprocess.run(
        [bash_bin, "-n", str(CUDA_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    # Exercise launcher argument construction with a fake PYTHON stub.
    stub_py = tmp_path / "fake_python.sh"
    stub_py.write_text(
        "#!/usr/bin/env bash\n"
        f'"{sys.executable}" -c '
        "'import json, os, sys; "
        'open(os.environ["CAPTURE_JSON"], "w", encoding="utf-8").write('
        'json.dumps({"argv": sys.argv[1:], '
        '"GPUS_PER_NODE": os.environ.get("GPUS_PER_NODE"), '
        '"NPROC_PER_NODE": os.environ.get("NPROC_PER_NODE"), '
        '"WORLD_SIZE": os.environ.get("WORLD_SIZE"), '
        '"NODE_RANK": os.environ.get("NODE_RANK")}))\' '
        '"$@"\n'
        'exit "${STUB_EXIT_CODE:-0}"\n',
        encoding="utf-8",
    )
    stub_py.chmod(stub_py.stat().st_mode | stat.S_IXUSR)

    def _run_launcher(extra_env: dict[str, str], extra_args: list[str] | None = None):
        capture_path = tmp_path / f"capture_{len(list(tmp_path.glob('capture_*.json')))}.json"
        out_dir = tmp_path / f"out_{capture_path.stem}"
        env = os.environ.copy()
        env.update(
            {
                "PYTHON": str(stub_py),
                "MODEL": "/fake/Ling-3.0-tiny",
                "DATASET": "/fake/science.jsonl",
                "OUTPUT_DIR": str(out_dir),
                "GPUS_PER_NODE": "4",
                "NPROC_PER_NODE": "99",
                "CAPTURE_JSON": str(capture_path),
            }
        )
        env.update(extra_env)
        proc = subprocess.run(
            [bash_bin, str(CUDA_SCRIPT), *(extra_args or [])],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        captured = (
            json.loads(capture_path.read_text(encoding="utf-8"))
            if capture_path.exists()
            else None
        )
        return proc, captured, out_dir

    # 1. Normal launch: GPUS_PER_NODE overrides stale NPROC_PER_NODE, snapshots written.
    proc_norm, cap_norm, out_norm = _run_launcher({})
    assert proc_norm.returncode == 0, proc_norm.stderr
    assert cap_norm is not None
    assert cap_norm["GPUS_PER_NODE"] == "4"
    assert cap_norm["NPROC_PER_NODE"] == "4"
    assert cap_norm["WORLD_SIZE"] == "4"
    assert cap_norm["NODE_RANK"] == "0"
    argv_norm: list[str] = cap_norm["argv"]
    sft_idx_norm = argv_norm.index("sft")
    swift_tail_norm = argv_norm[sft_idx_norm:]
    assert "--ddp_timeout" in swift_tail_norm
    assert swift_tail_norm[swift_tail_norm.index("--ddp_timeout") + 1] == "3600"
    assert swift_tail_norm[swift_tail_norm.index("--add_version") + 1] == "false"
    assert swift_tail_norm[swift_tail_norm.index("--split_dataset_ratio") + 1] == "0"
    assert "--packing_length" in swift_tail_norm
    assert list(out_norm.glob("swift_sft_cuda-*.sh"))
    assert list(out_norm.glob("sft_cuda-*.yaml"))

    # 2. Probed launch receives the exact same SWIFT_ARGS as normal mode (excluding output_dir).
    probe_out = tmp_path / "probe.jsonl"
    proc_probe, cap_probe, _ = _run_launcher(
        {"PROBE_FILE": str(probe_out), "PROBE_OVERWRITE": "true", "OUTPUT_DIR": str(out_norm)}
    )
    assert proc_probe.returncode == 0, proc_probe.stderr
    assert cap_probe is not None
    argv_probe: list[str] = cap_probe["argv"]
    assert "measure_cuda_baseline.py" in argv_probe[argv_probe.index("run") - 1]
    assert "--overwrite" in argv_probe
    assert "--" in argv_probe
    swift_tail_probe = argv_probe[argv_probe.index("--") + 1 :]
    assert swift_tail_probe == swift_tail_norm

    # 3. PACKING=false omits --packing_length; RESUME_FROM_CHECKPOINT forwards checkpoint.
    proc_unpack, cap_unpack, _ = _run_launcher(
        {"PACKING": "false", "RESUME_FROM_CHECKPOINT": "/fake/checkpoint-50"}
    )
    assert proc_unpack.returncode == 0, proc_unpack.stderr
    assert cap_unpack is not None
    assert "--packing_length" not in cap_unpack["argv"]
    assert "--resume_from_checkpoint" in cap_unpack["argv"]
    assert (
        cap_unpack["argv"][cap_unpack["argv"].index("--resume_from_checkpoint") + 1]
        == "/fake/checkpoint-50"
    )

    # 4. Invalid PACKING fails with exit code 2.
    proc_bad, _, _ = _run_launcher({"PACKING": "maybe"})
    assert proc_bad.returncode == 2

    # 5. Non-zero worker exit propagates through tee via pipefail.
    proc_fail, _, _ = _run_launcher({"STUB_EXIT_CODE": "17"})
    assert proc_fail.returncode == 17


def test_baseline_param_deltas_normalizes_locally_before_cross_rank_max(monkeypatch):
    mod = _load_script_module("measure_cuda_baseline_deltas", BASELINE_SCRIPT)

    # Rank 0: base norm=1.0, diff norm=0.5 -> local rel=0.5.
    # Rank 1: base norm=1000.0, diff norm=1.0 -> local rel=0.001.
    # Correct MAX-of-local-rel is 0.5, NOT max(diff)/max(base) = 1.0/1000.0 = 0.001.
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 0.0]]))
    before = {"weight": model.weight.detach().reshape(-1).clone()}
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.5, 0.0], [0.0, 0.0]]))

    monkeypatch.setattr(mod, "_gather", lambda item: [item, ([], [], [4])])
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def fake_all_reduce(tensor: torch.Tensor, op=None):
        rank1_vals = torch.tensor([[1.0, 1.0 / (1000.0 + 1e-8)]], dtype=tensor.dtype)
        tensor.copy_(torch.maximum(tensor, rank1_vals))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    deltas = mod._compute_param_deltas(model, before)
    entry = deltas["weight"]
    assert entry["sampled_delta_l2"] == pytest.approx(1.0)
    assert entry["sampled_rel_delta"] == pytest.approx(0.5 / (1.0 + 1e-8))
    assert entry["num_sampled_elements"] == 8
    assert entry["updated"] is True


def _make_probe_run_records(
    *,
    run_id: str,
    start_step: int,
    step_specs: list[tuple[int, float, int, int, float]],
    max_steps: int,
    begin_opt_step: int | None,
    end_opt_step: int,
    begin_lr: float,
    end_lr: float,
    begin_epoch: int,
    end_epoch: int,
    world_size: int = 2,
) -> list[dict]:
    records: list[dict] = [
        {
            "event": "train_begin",
            "run_id": run_id,
            "world_size": world_size,
            "global_step": start_step,
            "max_steps": max_steps,
            "scheduler_horizon_steps": max_steps,
            "sp_size": 1,
            "ep_size": 1,
            "lr_scheduler_type": "cosine_with_min_lr",
            "optimizer_step": begin_opt_step,
            "scheduler_last_epoch": begin_epoch,
            "lr": [begin_lr],
            "optimizer_state_per_rank": [
                {
                    "min_optimizer_step": begin_opt_step,
                    "max_optimizer_step": begin_opt_step,
                    "num_state_params": 4 if begin_opt_step is not None else 0,
                    "num_params_with_step": 4 if begin_opt_step is not None else 0,
                    "scheduler_last_epoch": begin_epoch,
                    "param_group_lrs": [begin_lr],
                }
                for _ in range(world_size)
            ],
        }
    ]
    for gstep, step_time_s, eff_toks, sup_toks, loss_val in step_specs:
        records.append(
            {
                "event": "step",
                "run_id": run_id,
                "world_size": world_size,
                "global_step": gstep,
                "step_time_s": step_time_s,
                "num_effective_tokens": eff_toks,
                "num_supervised_tokens": sup_toks,
                "effective_tokens_per_s": eff_toks / step_time_s,
                "supervised_tokens_per_s": sup_toks / step_time_s,
                "lr_before_step": [begin_lr],
                "lr_after_step": [end_lr],
                "peak_allocated_gib_per_rank": [18.0 + 0.5 * gstep, 18.2 + 0.5 * gstep][:world_size],
                "peak_reserved_gib_per_rank": [22.0 + 0.5 * gstep, 22.5 + 0.5 * gstep][:world_size],
            }
        )
        records.append(
            {
                "event": "log",
                "run_id": run_id,
                "world_size": world_size,
                "global_step": gstep,
                "loss": loss_val,
                "learning_rate": begin_lr,
                "grad_norm": 0.7,
                "mfu": 0.008,
                "z_loss": 0.001,
            }
        )
    records.append(
        {
            "event": "train_end",
            "run_id": run_id,
            "world_size": world_size,
            "global_step": step_specs[-1][0],
            "max_steps": max_steps,
            "scheduler_horizon_steps": max_steps,
            "optimizer_step": end_opt_step,
            "scheduler_last_epoch": end_epoch,
            "lr": [end_lr],
            "optimizer_state_per_rank": [
                {
                    "min_optimizer_step": end_opt_step,
                    "max_optimizer_step": end_opt_step,
                    "num_state_params": 4,
                    "num_params_with_step": 4,
                    "scheduler_last_epoch": end_epoch,
                    "param_group_lrs": [end_lr],
                }
                for _ in range(world_size)
            ],
        }
    )
    return records


def test_baseline_summarizer_steady_state_validation_and_resume_continuity(tmp_path):
    mod = _load_script_module("measure_cuda_baseline_sum", BASELINE_SCRIPT)

    # 1. Steady-state metrics: aggregate TPS != mean-of-per-step TPS when step times vary.
    probe1 = tmp_path / "run1.jsonl"
    rec1 = _make_probe_run_records(
        run_id="run-1",
        start_step=0,
        step_specs=[
            (1, 5.0, 4000, 1000, 1.5),
            (2, 2.0, 4000, 1000, 1.2),
            (3, 6.0, 4000, 1000, 1.1),
        ],
        max_steps=3,
        begin_opt_step=None,
        end_opt_step=3,
        begin_lr=1e-5,
        end_lr=5e-6,
        begin_epoch=0,
        end_epoch=3,
    )
    probe1.write_text("\n".join(json.dumps(r) for r in rec1) + "\n", encoding="utf-8")

    out_dir = tmp_path / "summary1"
    summary = mod.summarize_probe_files([probe1], warmup_steps=1, output_dir=out_dir)
    assert summary["num_steps"] == 3
    assert summary["num_steady_steps"] == 2
    assert summary["steady_state_status"] == "ok"
    assert summary["step_time_s_mean"] == pytest.approx(4.0)
    assert summary["aggregate_effective_tokens_per_s"] == pytest.approx(8000 / 8.0)
    assert summary["effective_tokens_per_s_mean"] == pytest.approx((2000.0 + 4000.0 / 6.0) / 2.0)
    assert summary["aggregate_supervised_tokens_per_s"] == pytest.approx(2000 / 8.0)
    assert summary["peak_allocated_gib_per_rank"] == [19.5, 19.7]
    assert summary["peak_reserved_gib_per_rank"] == [23.5, 24.0]
    assert summary["resume_continuity"]["status"] == "not_applicable"
    assert (out_dir / "loss_curve.csv").exists()
    assert (out_dir / "baseline_summary.json").exists()

    # 2. Short run (num_steps <= warmup_steps) reports insufficient_data rather than warmup fallback.
    short_summary = mod.summarize_probe_files(
        [probe1], warmup_steps=3, output_dir=tmp_path / "summary_short"
    )
    assert short_summary["steady_state_status"] == "insufficient_data"
    assert short_summary["num_steady_steps"] == 0
    assert short_summary["step_time_s_mean"] is None

    # 3. Resume continuity: horizon changed (3 -> 5) -> continuation_only_horizon_changed.
    probe2_horizon = tmp_path / "run2_horizon.jsonl"
    rec2_horizon = _make_probe_run_records(
        run_id="run-2-horizon",
        start_step=3,
        step_specs=[(4, 2.0, 4000, 1000, 1.0), (5, 2.0, 4000, 1000, 0.9)],
        max_steps=5,
        begin_opt_step=3,
        end_opt_step=5,
        begin_lr=5e-6,
        end_lr=4e-6,
        begin_epoch=3,
        end_epoch=5,
    )
    probe2_horizon.write_text(
        "\n".join(json.dumps(r) for r in rec2_horizon) + "\n", encoding="utf-8"
    )
    sum_horizon = mod.summarize_probe_files(
        [probe1, probe2_horizon], warmup_steps=1, output_dir=tmp_path / "summary_horizon"
    )
    assert sum_horizon["resume_continuity"]["status"] == "continuation_only_horizon_changed"
    assert sum_horizon["resume_continuity"]["strict_horizon_match"] is False

    # 4. Resume continuity: matching horizon (5 -> 5) and state -> passed.
    probe1_h5 = tmp_path / "run1_h5.jsonl"
    rec1_h5 = _make_probe_run_records(
        run_id="run-1-h5",
        start_step=0,
        step_specs=[(1, 2.0, 4000, 1000, 1.5), (2, 2.0, 4000, 1000, 1.2), (3, 2.0, 4000, 1000, 1.1)],
        max_steps=5,
        begin_opt_step=None,
        end_opt_step=3,
        begin_lr=1e-5,
        end_lr=5e-6,
        begin_epoch=0,
        end_epoch=3,
    )
    probe1_h5.write_text("\n".join(json.dumps(r) for r in rec1_h5) + "\n", encoding="utf-8")
    sum_passed = mod.summarize_probe_files(
        [probe1_h5, probe2_horizon], warmup_steps=1, output_dir=tmp_path / "summary_passed"
    )
    assert sum_passed["resume_continuity"]["status"] == "passed"
    assert sum_passed["resume_continuity"]["strict_horizon_match"] is True

    # 5. Resume continuity: optimizer step mismatch -> failed.
    probe2_bad = tmp_path / "run2_bad.jsonl"
    rec2_bad = _make_probe_run_records(
        run_id="run-2-bad",
        start_step=3,
        step_specs=[(4, 2.0, 4000, 1000, 1.0)],
        max_steps=5,
        begin_opt_step=0,
        end_opt_step=1,
        begin_lr=5e-6,
        end_lr=4e-6,
        begin_epoch=3,
        end_epoch=4,
    )
    probe2_bad.write_text("\n".join(json.dumps(r) for r in rec2_bad) + "\n", encoding="utf-8")
    sum_failed = mod.summarize_probe_files(
        [probe1_h5, probe2_bad], warmup_steps=0, output_dir=tmp_path / "summary_failed"
    )
    assert sum_failed["resume_continuity"]["status"] == "failed"

    # 6. Missing train_end, duplicate global_step, and mismatched world_size must raise ValueError.
    no_end = tmp_path / "no_end.jsonl"
    no_end.write_text("\n".join(json.dumps(r) for r in rec1[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing train_end"):
        mod.summarize_probe_files([no_end], warmup_steps=0, output_dir=tmp_path / "err1")

    dup_step = tmp_path / "dup_step.jsonl"
    rec_dup = list(rec1)
    rec_dup.insert(3, dict(rec1[1]))
    dup_step.write_text("\n".join(json.dumps(r) for r in rec_dup) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        mod.summarize_probe_files([dup_step], warmup_steps=0, output_dir=tmp_path / "err2")

    bad_ws = tmp_path / "bad_ws.jsonl"
    rec_ws = _make_probe_run_records(
        run_id="run-ws1",
        start_step=3,
        step_specs=[(4, 2.0, 4000, 1000, 1.0)],
        max_steps=5,
        begin_opt_step=3,
        end_opt_step=4,
        begin_lr=5e-6,
        end_lr=4e-6,
        begin_epoch=3,
        end_epoch=4,
        world_size=1,
    )
    bad_ws.write_text("\n".join(json.dumps(r) for r in rec_ws) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="world_size"):
        mod.summarize_probe_files([probe1_h5, bad_ws], warmup_steps=0, output_dir=tmp_path / "err3")


def test_baseline_probe_refuses_nonempty_file_without_overwrite(tmp_path):
    mod = _load_script_module("measure_cuda_baseline_file", BASELINE_SCRIPT)

    existing = tmp_path / "existing.jsonl"
    existing.write_text('{"event":"stale"}\n', encoding="utf-8")

    probe_safe = mod._Probe(existing, overwrite=False)
    probe_safe.is_primary = True
    with pytest.raises(FileExistsError):
        probe_safe._emit("train_begin", global_step=0)

    probe_overwrite = mod._Probe(existing, overwrite=True)
    probe_overwrite.is_primary = True
    probe_overwrite._emit("train_begin", global_step=0)
    lines = existing.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["event"] == "train_begin"


def test_alignment_cli_validation_rejects_unsupported_flags():
    from torchturbo.engine.config import DistributedBackend, MixedPrecisionPolicy

    mod = _load_script_module("verify_cuda_alignment_cli", ALIGNMENT_SCRIPT)

    base = ["--model", "/m", "--dataset", "/d"]
    parsed = mod.parse_args(base + ["--cpu-offload", "full", "--no-loss-chunk", "--loss-chunk-size", "0"])
    assert parsed.cpu_offload == "full"
    assert parsed.ep_size == 1

    # Verify _build_alignment_engine_config preserves TorchTurbo enum types and overrides.
    cfg_args = mod.parse_args(base + ["--tt-config", str(CUDA_YAML), "--cpu-offload", "none"])
    engine_cfg = mod._build_alignment_engine_config(cfg_args)
    assert engine_cfg.backend is DistributedBackend.FSDP2
    assert engine_cfg.mixed_precision is MixedPrecisionPolicy.BF16
    assert engine_cfg.backend_config.cpu_offload.enabled is False
    assert engine_cfg.moe.z_loss_coeff == 0.0
    serialized = mod._serialize_engine_config(engine_cfg)
    assert serialized["backend"] == "fsdp2"
    assert serialized["mixed_precision"] == "bf16"

    for bad_args in (
        ["--ep-size", "2"],
        ["--seq-len", "0"],
        ["--seq-len", "128", "--min-len", "256"],
        ["--sample-index", "-1"],
        ["--loss-chunk-size", "0"],
        ["--cpu-offload", "optimizer"],
    ):
        with pytest.raises(SystemExit):
            mod.parse_args(base + bad_args)


def test_alignment_grad_coverage_finiteness_unpack_and_flip_validation():
    mod = _load_script_module("verify_cuda_alignment_math", ALIGNMENT_SCRIPT)

    # Routing flip validation.
    ref_topk = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
    tt_topk = torch.tensor([[3, 2, 1, 0], [4, 5, 6, 9]], dtype=torch.long)
    flip = mod._compute_routing_flip_stats(ref_topk, tt_topk, num_experts=16)
    assert flip["num_tokens"] == 2
    assert flip["num_flipped_tokens"] == 1
    assert flip["num_mismatched_slots"] == 1
    assert flip["num_total_slots"] == 8
    assert flip["token_flip_rate"] == pytest.approx(0.5)
    assert flip["slot_mismatch_rate"] == pytest.approx(1 / 8)

    with pytest.raises(ValueError, match="Duplicate"):
        mod._compute_routing_flip_stats(
            torch.tensor([[0, 0]], dtype=torch.long),
            torch.tensor([[0, 1]], dtype=torch.long),
        )
    with pytest.raises(ValueError, match="Out-of-range"):
        mod._compute_routing_flip_stats(
            torch.tensor([[0, 1]], dtype=torch.long),
            torch.tensor([[0, 8]], dtype=torch.long),
            num_experts=8,
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        mod._compute_routing_flip_stats(ref_topk, tt_topk[:1])

    # Gradient report strict coverage, shape, and finiteness checks.
    g_ref = {"p": torch.tensor([3.0, 4.0])}
    g_tt = {"p": torch.tensor([3.0, 4.1])}
    rows, max_rel, cov = mod._compute_grad_report(g_tt, g_ref, expected_names={"p"})
    assert len(rows) == 1
    assert rows[0]["within_5pct"] is True
    assert rows[0]["ref_is_zero"] is False
    assert rows[0]["max_abs_diff"] == pytest.approx(0.1)
    assert max_rel == pytest.approx(0.1 / (5.0 + mod.EPS))
    assert cov == {"num_expected": 1, "num_compared": 1, "missing_tt": [], "missing_ref": []}

    with pytest.raises(RuntimeError, match="non-empty"):
        mod._compute_grad_report({}, {})
    with pytest.raises(RuntimeError, match="Incomplete gradient coverage"):
        mod._compute_grad_report(g_tt, g_ref, expected_names={"p", "missing_param"})
    with pytest.raises(ValueError, match="shape mismatch"):
        mod._compute_grad_report({"p": torch.zeros(3)}, g_ref, expected_names={"p"})
    with pytest.raises(FloatingPointError, match="Non-finite"):
        mod._compute_grad_report(
            {"p": torch.tensor([float("nan"), 1.0])}, g_ref, expected_names={"p"}
        )

    # Packed MoE gradient unpacking and shape enforcement.
    e, h, inter = 2, 3, 4
    fc1 = torch.arange(e * h * 2 * inter, dtype=torch.float32).view(e * h, 2 * inter)
    fc2 = torch.arange(e * inter * h, dtype=torch.float32).view(e * inter, h)
    unpacked = mod._unpack_torchturbo_moe_grads(
        fc1, fc2, num_experts=e, hidden_size=h, moe_intermediate_size=inter, expert_prefix="mlp.experts."
    )
    assert unpacked["mlp.experts.all_gate_proj.weight"].shape == (e, inter, h)
    assert unpacked["mlp.experts.all_up_proj.weight"].shape == (e, inter, h)
    assert unpacked["mlp.experts.all_down_proj.weight"].shape == (e, h, inter)
    with pytest.raises(ValueError, match="fc1_linear"):
        mod._unpack_torchturbo_moe_grads(
            fc1[:-1], fc2, num_experts=e, hidden_size=h, moe_intermediate_size=inter, expert_prefix="mlp.experts."
        )


def test_alignment_preflight_packing_acceptance_and_markdown(tmp_path):
    mod = _load_script_module("verify_cuda_alignment_report", ALIGNMENT_SCRIPT)

    # Real bridge_packed_inputs CPU check.
    seq_a = {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]}
    seq_b = {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}
    packed = mod._audit_packed_boundary(seq_a, seq_b)
    assert packed["packed_cu_seqlens"] == [0, 4, 7]
    assert packed["packed_max_length_q"] == 4
    assert packed["packed_boundary_check_ok"] is True

    # Preflight raises ValueError (not AssertionError) on invariant violation.
    valid_cfg = {
        "num_hidden_layers": 24,
        "num_kda_layers": 18,
        "mla_layer_indices": [3, 7, 11, 15, 19, 23],
        "first_k_dense_replace": 1,
        "num_experts": 128,
        "num_shared_experts": 1,
        "num_experts_per_tok": 8,
        "num_nextn_predict_layers": 0,
        "num_mtp_weight_keys": 0,
        "missing_shard_files": [],
    }
    valid_batch = {
        "clean_thinking_exact_jinja_match": True,
        "clean_thinking_masking_ok": True,
        "non_thinking_exact_jinja_match": True,
        "non_thinking_empty_think_masked": True,
        "multi_turn_masking_ok": True,
        "packed_boundary_check_ok": True,
        "exact_jinja_match_after_post_think_newline_norm": True,
        "num_supervised_next_tokens": 32,
    }
    mod.validate_preflight(valid_cfg, valid_batch)
    with pytest.raises(ValueError, match="missing safetensors shards"):
        mod.validate_preflight({**valid_cfg, "missing_shard_files": ["a.safetensors"]}, valid_batch)
    with pytest.raises(ValueError, match="packed_boundary_check_ok"):
        mod.validate_preflight(valid_cfg, {**valid_batch, "packed_boundary_check_ok": False})

    # Strict JSON writer forbids NaN.
    with pytest.raises(ValueError):
        mod._write_json_report(tmp_path / "nan.json", {"loss": float("nan")})

    # Acceptance gate + Markdown rendering.
    cov = {"num_expected": 1, "num_compared": 1, "missing_tt": [], "missing_ref": []}
    rows = [
        {
            "parameter": "p",
            "shape": [2],
            "ref_l2": 5.0,
            "tt_l2": 5.08,
            "diff_l2": 0.1,
            "max_abs_diff": 0.1,
            "rel_l2": 0.02,
            "ref_is_zero": False,
            "within_5pct": True,
        }
    ]
    flip = {
        "num_tokens": 2,
        "topk": 4,
        "num_flipped_tokens": 1,
        "num_mismatched_slots": 1,
        "num_total_slots": 8,
        "token_flip_rate": 0.5,
        "slot_mismatch_rate": 0.125,
    }
    report = {
        "provenance": {"git_head": "abc123", "working_tree_dirty": False},
        "torchturbo_commit": "abc123",
        "world_size": 2,
        "gpu_name": "NVIDIA A100-PCIE-40GB",
        "gpu_memory_gib": 39.49,
        "torch_version": "2.10.0+cu128",
        "cuda_version": "12.8",
        "tt_config": "sft_cuda.yaml",
        "resolved_ops": {"kda": "fla_kda", "causal_conv1d": "fla_causal_conv1d"},
        "ep_size": 1,
        "cpu_offload": "none",
        "loss_chunk_enabled": True,
        "loss_chunk_size": 1024,
        "mtp_enabled": False,
        "moe_aux_loss_coeff": 0.0,
        "moe_z_loss_coeff": 0.0,
        "template_audit": {
            "sample_index": 0,
            "sample_sha256": "deadbeef" * 8,
            "seq_len": 833,
            "num_supervised_next_tokens": 197,
        },
        "loss_ref": 0.67,
        "loss_torchturbo": 0.672,
        "loss_rel_err": 0.003,
        "loss_within_1pct": True,
        "max_grad_rel_l2": 0.16,
        "median_grad_rel_l2": 0.13,
        "grad_coverage": cov,
        "gradient_comparisons": rows,
        "free_routing_flip_summary": {
            "num_moe_layers": 1,
            "mean_token_flip_rate": 0.5,
            "max_token_flip_rate": 0.5,
            "max_flip_layer": 1,
            "mean_slot_mismatch_rate": 0.125,
            "per_layer": [{"layer_index": 1, **flip}],
        },
        "pinned_routing_e2e": {
            "loss_torchturbo": 0.671,
            "loss_rel_err": 0.0015,
            "loss_within_1pct": True,
            "max_grad_rel_l2": 0.02,
            "median_grad_rel_l2": 0.02,
            "num_grads_within_5pct": 1,
            "all_grads_within_5pct": True,
            "grad_coverage": cov,
            "pinned_layers_hit": [1],
            "all_moe_layers_pinned": True,
            "max_pinned_prob_abs_diff": 1e-4,
            "gradient_comparisons": rows,
        },
        "isolated_layers": [
            {
                "layer_index": layer_idx,
                "layer_type": layer_type,
                "output_rel_l2": 0.001,
                "input_grad_rel_l2": 0.002,
                "max_grad_rel_l2": 0.02,
                "median_grad_rel_l2": 0.02,
                "max_overall_rel_l2": 0.02,
                "all_within_5pct": True,
                "grad_coverage": cov,
                "routing_flip_stats": flip if layer_idx > 0 else None,
                "comparisons": rows,
            }
            for layer_idx, layer_type in mod.ISOLATED_LAYERS
        ],
    }
    passed, reasons = mod.evaluate_alignment_acceptance(report)
    assert passed is True
    assert reasons == []

    report["acceptance"] = {"passed": passed, "reasons": reasons}
    md = mod._format_alignment_markdown(report)
    assert "Acceptance verdict: `PASS`" in md
    assert "Full 24L E2E (Free Routing)" in md
    assert "Full 24L E2E (Pinned Routing)" in md
    assert "Isolated L0 (KDA+Dense)" in md
    assert "MoE Flip Attribution" in md

    # Failure cases must be caught by evaluate_alignment_acceptance.
    bad_pinned = {
        **report,
        "pinned_routing_e2e": {**report["pinned_routing_e2e"], "all_moe_layers_pinned": False},
    }
    ok, fail_reasons = mod.evaluate_alignment_acceptance(bad_pinned)
    assert ok is False
    assert any("all MoE layers" in r for r in fail_reasons)

    bad_iso = {
        **report,
        "isolated_layers": [
            {**report["isolated_layers"][0], "all_within_5pct": False},
            *report["isolated_layers"][1:],
        ],
    }
    ok, fail_reasons = mod.evaluate_alignment_acceptance(bad_iso)
    assert ok is False
    assert any("Isolated L0" in r for r in fail_reasons)
