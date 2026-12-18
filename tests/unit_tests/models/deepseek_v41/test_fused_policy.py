import sys
from types import SimpleNamespace

import pytest

from torchturbo.engine.config import EngineConfig, MixedPrecisionPolicy, OpsConfig
from torchturbo.models.deepseek_v41 import DeepseekV41Config, TurboDeepseekV41ForCausalLM
from torchturbo.models.deepseek_v41.npu import check_fused_ops
from torchturbo.ops import OpPolicy
from torchturbo.runtime import TurboDevice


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
        "hidden_size": 5120, "compress_ratios": [0, 2], "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1], "index_head_dim": 128,
    }).text_config

    def check_kernel(_config, enabled):
        if enabled == ("mhc_pre",):
            raise ImportError("No training kernel")

    def check_mla(_config, _dtype):
        pass

    monkeypatch.setattr(npu, "check_fused_ops", check_kernel)
    monkeypatch.setattr(npu, "check_mla_config", check_mla)
    monkeypatch.setattr(npu, "check_indexer_kernels", lambda config: None)
    monkeypatch.setattr(npu, "get_ops", lambda: SimpleNamespace(get_impl=lambda *a, **kw: None))
    monkeypatch.delenv("TORCH_TURBO_DISABLE_V41_FUSED_COMPRESSOR", raising=False)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", SimpleNamespace(compressor=lambda: None))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=lambda: None))
    engine_config = EngineConfig(ops=OpsConfig(overrides={"swiglu": "torch_swiglu"}))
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

    def no_mla(_config, _dtype):
        raise ValueError("Unsupported head dimension")

    monkeypatch.setattr(npu, "check_mla_config", no_mla)
    assert npu.resolve_fused_ops(config, engine_config) == npu.NpuFusionPlan(("rms_norm", "mhc_post"))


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
    selected = npu_compressor.select_compressor(hidden_size)

    if expect_cann:
        assert selected.func is npu_compressor.compress_csa2
        assert selected.keywords["cann"] is vendor_compressor
    else:
        assert selected is None
