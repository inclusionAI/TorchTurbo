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
    fused = ("rms_norm",)
    monkeypatch.setattr(npu, "resolve_fused_ops", lambda config, engine: fused)
    with TurboDeepseekV41ForCausalLM.init_context(restored, EngineConfig()):
        assert model._npu_fusion_plan.get() is fused
    with TurboDeepseekV41ForCausalLM.init_context(restored, EngineConfig(ops=OpsConfig(policy=OpPolicy.NATIVE))):
        assert model._npu_fusion_plan.get() == ()


def test_auto_fusion_prefers_supported_providers_and_honors_overrides(monkeypatch):
    from torchturbo.models.deepseek_v41 import npu

    config = DeepseekV41Config(text_config={
        "compress_ratios": [0, 2], "index_source_layer_ids": [1], "index_head_dim": 128,
    }).text_config

    def check_kernel(_config, enabled):
        if enabled == ("mhc_pre",):
            raise ImportError("No training kernel")

    monkeypatch.setattr(npu, "check_fused_ops", check_kernel)
    monkeypatch.setattr(npu, "get_ops", lambda: SimpleNamespace(get_impl=lambda *a, **kw: None))
    engine_config = EngineConfig(ops=OpsConfig(overrides={"swiglu": "torch_swiglu"}))
    assert npu.resolve_fused_ops(config, engine_config) == ("rms_norm", "mhc_post")


def test_auto_fusions_require_engine_bf16(config):
    from torchturbo.models.deepseek_v41 import npu

    engine_config = EngineConfig(mixed_precision=MixedPrecisionPolicy.FP32)
    assert npu.resolve_fused_ops(config.text_config, engine_config) == ()


@pytest.mark.parametrize(
    "changes,error", [({"hc_mult": 2}, "hc_mult"), ({"hidden_size": 192}, "hidden_size"),
                      ({"hc_sinkhorn_iters": 10}, "hc_sinkhorn_iters")]
)
def test_mhc_rejects_unsupported_arch22_configuration_before_loading_kernels(changes, error):
    config = DeepseekV41Config(text_config=changes)
    with pytest.raises(ValueError, match=error):
        check_fused_ops(config.text_config, ("mhc_pre",))
