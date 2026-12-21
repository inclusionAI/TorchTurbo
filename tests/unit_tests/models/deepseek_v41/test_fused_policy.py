import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.npu import check_fused_ops
from torchturbo.ops import OpBinding, OpDispatcher, OpImplKind, OpPolicy, OpRegistry
from torchturbo.ops.plugins import OpPluginSpec
from torchturbo.ops.registry import registry
from torchturbo.runtime import TurboDevice
from torchturbo.runtime.npu import NpuRuntime


@pytest.mark.parametrize("value", [[], ["rms_norm"]])
def test_legacy_model_fusions_follow_engine_policy(config, monkeypatch, value):
    from torchturbo.models.deepseek_v41 import model, npu

    saved = config.to_dict()
    saved["text_config"]["npu_fused_ops"] = value
    with pytest.warns(FutureWarning, match="npu_fused_ops is retired"):
        restored = DeepseekV41Config.from_dict(saved)
    assert "npu_fused_ops" not in restored.to_dict()["text_config"]

    monkeypatch.setattr(model, "get_device_runtime", lambda: SimpleNamespace(turbo_device=TurboDevice.NPU))
    fused = npu.NpuFusionPlan(("rms_norm",))
    monkeypatch.setattr(npu, "resolve_fused_ops", lambda config, engine: fused)
    with TurboDeepseekV41ForCausalLM.init_context(restored, EngineConfig()):
        assert model._npu_fusion_plan.get() is fused
    with TurboDeepseekV41ForCausalLM.init_context(restored, EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE))):
        assert model._npu_fusion_plan.get() is None


def test_auto_fusion_prefers_supported_providers_and_honors_overrides(monkeypatch):
    from torchturbo.models.deepseek_v41 import npu

    config = DeepseekV41Config(text_config={
        "hidden_size": 5120, "head_dim": 512, "num_attention_heads": 64, "sliding_window": 128,
        "compress_ratios": [0, 2], "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1], "index_head_dim": 128,
    }).text_config

    def check_kernel(_config, enabled):
        if enabled == ("mhc_pre",):
            raise ImportError("No training kernel")

    monkeypatch.setattr(npu, "check_fused_ops", check_kernel)
    monkeypatch.setattr(npu, "check_indexer_kernels", lambda config: None)
    monkeypatch.delenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", raising=False)
    vendor = SimpleNamespace(
        compressor=lambda: None, sparse_flash_mla=lambda: None, sparse_flash_mla_metadata=lambda: None,
        sparse_flash_mla_grad=lambda: None, sparse_flash_mla_grad_metadata=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", vendor)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=lambda: None))
    engine_config = EngineConfig(ops=OpsConfig(overrides={"swiglu": "torch_swiglu"}))
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, overrides=engine_config.ops.overrides)
    monkeypatch.setattr(npu, "get_ops", lambda: dispatcher)
    other_fusions = ("rms_norm", "mhc_post", "sparse_attention", "lightning_indexer")
    plan = npu.resolve_fused_ops(config, engine_config)
    assert plan.enabled == (*other_fusions, "csa2_compressor")
    assert plan.compressor.func is npu.compress_csa2

    with monkeypatch.context() as patch:
        patch.setattr(config, "hidden_size", 128)
        assert npu.resolve_fused_ops(config, engine_config) == npu.NpuFusionPlan(other_fusions)
    with monkeypatch.context() as patch:
        patch.setattr(config, "kv_source_layer_ids", [])
        assert npu.resolve_fused_ops(config, engine_config) == npu.NpuFusionPlan(other_fusions)

    with monkeypatch.context() as patch:
        overrides = {"rms_norm": "torch_rms_norm", "swiglu": "torch_swiglu"}
        native = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, overrides=overrides)
        patch.setattr(npu, "get_ops", lambda: native)
        plan = npu.resolve_fused_ops(config, EngineConfig(ops=OpsConfig(overrides=overrides)))
        assert plan == npu.NpuFusionPlan(("mhc_post", "sparse_attention", "lightning_indexer"))

    without_mla = npu.NpuFusionPlan(("rms_norm", "mhc_post"))
    with monkeypatch.context() as patch:
        patch.setattr(config, "head_dim", 64)
        assert npu.resolve_fused_ops(config, engine_config) == without_mla

    # A fresh dispatcher must reject a forward-only installation.
    vendor.sparse_flash_mla_grad = None
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry, overrides=engine_config.ops.overrides)
    assert npu.resolve_fused_ops(config, engine_config) == without_mla


@pytest.mark.parametrize("override,builtins", [(False, False), (False, True), (True, True)])
def test_dispatcher_plugins_reach_model_calls(monkeypatch, override, builtins):
    from torchturbo.models.deepseek_v41 import npu
    from torchturbo.models.deepseek_v41.packed_metadata import metadata_from_segments

    calls = []

    def rms(x, gamma, eps):
        calls.append("rms_norm")
        assert gamma.dtype == torch.float32
        return (x.float() * gamma).to(x.dtype)

    def swiglu(x):
        calls.append("swiglu")
        assert x.dtype == torch.float32
        gate, up = x.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up

    def mla(q, kv, *args, **kwargs):
        calls.append("sparse_flash_mla")
        assert kwargs["cu_seq_lens_q"].tolist() == [0, 2]
        return q + kv

    def pool(x, wkv, wgate, boundaries, num_blocks, head_dim):
        calls.append("compressor")
        return x[:num_blocks, :head_dim]

    targets = {"rms_norm": rms, "swiglu": swiglu, "sparse_flash_mla": mla, "compressor": pool}
    bindings = [
        OpBinding(
            op_name=name, impl_name=f"external::{name}", target=target,
            devices=(TurboDevice.NPU,), priority=1 if override else 200,
        )
        for name, target in targets.items()
    ]
    overrides = {b.op_name: b.impl_name for b in bindings} if override else {}
    monkeypatch.delenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", raising=False)

    def unexpected(*args, **kwargs):
        pytest.fail("The selected plugin must receive this call.")

    torch_npu = SimpleNamespace(npu_rms_norm=unexpected, npu_swiglu=unexpected)
    vendor = SimpleNamespace(
        compressor=unexpected, sparse_flash_mla=unexpected, sparse_flash_mla_metadata=unexpected,
        sparse_flash_mla_grad=unexpected, sparse_flash_mla_grad_metadata=unexpected,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu if builtins else None)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", vendor if builtins else None)
    # Discover built-ins first and keep plugin registrations local to this test.
    builtin = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    if builtins:
        for name in targets:
            assert builtin.get_impl(name).op_spec().kind is not OpImplKind.NATIVE
    local = OpRegistry()
    for spec in registry.list():
        local.register(spec)
    dispatcher = OpDispatcher(
        device_runtime=NpuRuntime(), registry=local, overrides=overrides,
        plugin_specs=[OpPluginSpec("external", bindings)],
    )
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", dispatcher)
    cfg = DeepseekV41Config(text_config={
        "hidden_size": 1024, "head_dim": 512, "num_attention_heads": 2, "sliding_window": 128,
        "compress_ratios": [2], "kv_source_layer_ids": [0], "index_source_layer_ids": [],
    }).text_config
    plan = npu.resolve_fused_ops(cfg, EngineConfig(ops=OpsConfig(overrides=overrides)))
    assert {"rms_norm", "gated_activation", "sparse_attention", "csa2_compressor"} <= set(plan.enabled)

    norm = npu.DeepseekV41RMSNorm(512)
    npu.install_fused_ops(norm, plan.enabled)
    x = torch.ones(1, 2, 1024, dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.long)
    hidden = norm(x[..., :512])
    activated = npu._fused_swiglu(hidden, hidden, 0)
    attention = npu.packed_sparse_attention(
        hidden.unsqueeze(2), hidden, None, None, torch.zeros(1), 1.0, 0, metadata_from_segments(mask), 0,
    )
    compressor = npu.DeepseekV41Compressor(cfg, 2)
    latent = plan.compressor(compressor, x, mask, None)
    assert calls == ["rms_norm", "swiglu", "sparse_flash_mla", "compressor", "rms_norm"]
    assert latent.dtype == hidden.dtype == attention.dtype == torch.bfloat16
    assert activated.dtype == torch.float32
    (activated.sum() + attention.sum() + latent.sum()).backward()
    assert x.grad.isfinite().all() and x.grad.count_nonzero()
    assert norm.weight.grad is not None and compressor.norm.weight.grad is not None


def test_missing_dispatcher_is_not_a_native_fallback(config, monkeypatch):
    from torchturbo.models.deepseek_v41 import npu

    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    monkeypatch.delenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", raising=False)
    with pytest.raises(RuntimeError, match="dispatcher is not configured"):
        npu.resolve_fused_ops(config.text_config, EngineConfig())
    with pytest.raises(RuntimeError, match="dispatcher is not configured"):
        npu.select_compressor(5120)


def test_auto_fusions_require_engine_bf16(config):
    from torchturbo.models.deepseek_v41 import npu

    engine_config = EngineConfig(mixed_precision=MixedPrecisionPolicy.FP32)
    assert npu.resolve_fused_ops(config.text_config, engine_config) == npu.NpuFusionPlan(())


@pytest.mark.parametrize(
    "changes,error", [({"hc_mult": 2}, "hc_mult"), ({"hidden_size": 192}, "hidden_size"),
                      ({"hc_sinkhorn_iters": 10}, "hc_sinkhorn_iters")]
)
def test_mhc_rejects_unsupported_arch22_configuration_before_loading_kernels(changes, error):
    config = DeepseekV41Config(text_config=changes)
    with pytest.raises(ValueError, match=error):
        check_fused_ops(config.text_config, ("mhc_pre",))


@pytest.mark.parametrize(
    "hidden_size,disabled,cann_available,rms_available,expect_cann",
    [(5120, False, True, True, True), (128, False, True, True, False), (5120, True, True, True, False),
     (5120, False, False, True, False), (5120, False, True, False, False)],
)
def test_csa2_selects_cann_or_native(
    monkeypatch, hidden_size, disabled, cann_available, rms_available, expect_cann,
):
    from torchturbo.models.deepseek_v41 import npu as npu_compressor

    def vendor_compressor(*args, **kwargs):
        pytest.fail("Provider selection should not execute the kernel.")

    monkeypatch.setenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", "1" if disabled else "0")
    monkeypatch.setitem(
        sys.modules, "cann_ops_transformer",
        SimpleNamespace(compressor=vendor_compressor) if cann_available else None,
    )
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=vendor_compressor if rms_available else None),
    )
    dispatcher = OpDispatcher(device_runtime=NpuRuntime(), registry=registry)
    monkeypatch.setattr(npu_compressor, "get_ops", lambda: dispatcher)
    selected = npu_compressor.select_compressor(hidden_size)

    if cann_available:
        # Pooling can run alone even if the model cannot also run RMSNorm.
        assert dispatcher.get_impl("compressor").op_spec().impl_name == "cann_compressor"
    if expect_cann:
        assert selected.func is npu_compressor.compress_csa2
        assert selected.keywords["provider"] is dispatcher.get_impl("compressor")
    else:
        assert selected is None
