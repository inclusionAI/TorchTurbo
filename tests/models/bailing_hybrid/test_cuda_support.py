"""Regression tests for Ling-3.0-tiny CUDA SFT configuration and runtime compatibility."""

from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from torchturbo.engine.config import EngineConfig
from torchturbo.engine.metrics.flops import ComputeProfile
from torchturbo.models.bailing_hybrid.configuration_bailing_moe_v3 import BailingMoeV3Config
from torchturbo.models.bailing_hybrid.mfu import BailingMoeV3Flops
from torchturbo.ops.providers.native.causal_conv1d import FlaCausalConv1d
from torchturbo.runtime.cuda import _CudaProfiler


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_tiny_cuda_yaml_loads_and_matches_tiny_constraints():
    cfg_path = REPO_ROOT / "scripts" / "runs" / "bailing_v3" / "sft_tiny_cuda.yaml"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    cfg = EngineConfig.from_dict(yaml.safe_load(cfg_path.read_text())["engine_config"])
    assert cfg.mixed_precision.value == "bf16"
    assert cfg.parallel_plan.sp_size == 1
    assert cfg.parallel_plan.ep_size == 2
    assert cfg.activation_checkpointing.enabled is True
    assert cfg.loss_chunk.enabled is True
    assert cfg.loss_chunk.chunk_size == 1024
    assert cfg.mfu.enabled is True
    assert cfg.mfu.card == "h100"
    assert cfg.mtp.enabled is False
    assert cfg.mtp.loss_scaling_factor == 0.0


def test_tiny_flops_recipe_accounts_for_hybrid_mla_kda_and_zero_mtp():
    tiny_cfg = BailingMoeV3Config(
        num_hidden_layers=24,
        hidden_size=1536,
        intermediate_size=4608,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=128,
        kv_lora_rank=512,
        q_lora_rank=256,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        layer_group_size=4,
        first_k_dense_replace=1,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=512,
        num_shared_experts=1,
        no_kda_lora=True,
        num_nextn_predict_layers=0,
        vocab_size=157184,
    )
    profile = ComputeProfile(
        batch_size=1,
        seq_length=2048,
        seq_segments=[2048],
        gradient_checkpointing=True,
    )
    recipe = BailingMoeV3Flops(tiny_cfg, profile)
    assert recipe.n_mla == 6
    assert recipe.n_kda == 18
    assert recipe.n_dense_ffn == 1
    assert recipe.n_moe_ffn == 23
    assert recipe.mtp_layers == 0
    comps = {c.name: c.fwd_flops for c in recipe.components()}
    assert not any(name.startswith("mtp") for name in comps)
    assert sum(comps.values()) > 0


def test_cuda_dockerfile_and_install_script_pin_matching_fla_commit():
    dockerfile = (REPO_ROOT / "docker" / "cuda" / "Dockerfile_x86_64").read_text()
    install_script = (
        REPO_ROOT / "scripts" / "runs" / "bailing_v3" / "install_swift_deps.sh"
    ).read_text()
    assert "954438d1" in dockerfile
    assert "954438d1" in install_script
    # FlaCausalConv1d availability should mirror fla.modules.convolution without modifying provider.
    provider = FlaCausalConv1d()
    try:
        from fla.modules.convolution import causal_conv1d  # noqa: F401
    except ImportError:
        assert provider.available() is False
    else:
        assert provider.available() is True


def test_cuda_profiler_creates_snapshot_parent_directory(tmp_path):
    trace_dir = tmp_path / "trace"
    profiler = _CudaProfiler(
        output_dir=str(trace_dir),
        worker_name="rank0",
        profiling_enabled=False,
        memory_snapshot_steps=1,
    )
    dumped_paths = []

    def fake_dump(path):
        assert Path(path).parent.is_dir()
        dumped_paths.append(path)

    with (
        patch.object(torch.cuda.memory, "_record_memory_history"),
        patch.object(torch.cuda.memory, "_dump_snapshot", side_effect=fake_dump),
    ):
        profiler.start()
        profiler.step()
        profiler.stop()

    assert len(dumped_paths) == 1
    assert Path(dumped_paths[0]).name == "rank0.pickle"


def test_dcp_map_optim_state_keeps_param_groups_ep_free():
    from torchturbo.engine.backends.fsdp2.checkpoint.dcp import DcpCheckpoint

    live_fqn = "model.layers.1.mlp.experts.fc1_linear.weight"
    save_names_rank0 = {live_fqn: "model.layers.1.mlp.experts.weight1::ep0"}
    save_names_rank1 = {live_fqn: "model.layers.1.mlp.experts.weight1::ep1"}
    live_optim = {
        "state": {live_fqn: {"step": torch.tensor(100.0)}},
        "param_groups": [{"lr": 1e-7, "betas": (0.9, 0.95), "params": [live_fqn]}],
    }
    stamped_r0 = DcpCheckpoint._map_optim_state(live_optim, save_names_rank0)
    stamped_r1 = DcpCheckpoint._map_optim_state(live_optim, save_names_rank1)

    # State keys stay per-EP-rank, while global param_groups have no ::ep suffix and match across ranks.
    assert "model.layers.1.mlp.experts.weight1::ep0" in stamped_r0["state"]
    assert "model.layers.1.mlp.experts.weight1::ep1" in stamped_r1["state"]
    assert stamped_r0["param_groups"] == stamped_r1["param_groups"]
    assert stamped_r0["param_groups"][0]["params"] == ["model.layers.1.mlp.experts.weight1"]

    # Round-trip load on rank 0 (including backward-compat with a legacy ::ep1 param_groups entry).
    current_names_r0 = {
        "model.layers.1.mlp.experts.weight1::ep0": live_fqn,
        "model.layers.1.mlp.experts.weight1": live_fqn,
    }
    restored = DcpCheckpoint._map_optim_state(stamped_r0, current_names_r0)
    assert live_fqn in restored["state"]
    assert restored["param_groups"][0]["params"] == [live_fqn]
    assert restored["param_groups"][0]["betas"] == (0.9, 0.95)

    legacy = {
        "state": stamped_r0["state"],
        "param_groups": [{"lr": 1e-7, "params": ["model.layers.1.mlp.experts.weight1::ep1"]}],
    }
    restored_legacy = DcpCheckpoint._map_optim_state(legacy, current_names_r0)
    assert restored_legacy["param_groups"][0]["params"] == [live_fqn]
