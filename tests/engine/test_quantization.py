"""FP8 module selection, conversion and checkpoint contracts."""

from importlib.util import find_spec

import pytest
from torch import nn

from torchturbo.engine.config import QuantizationConfig
from torchturbo.engine.model_fqn import ModelFQNMap
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.quantization.modules import apply_quantization


def test_disabled_or_no_targets_preserves_the_model():
    model = nn.Sequential(nn.Linear(64, 128))
    assert apply_quantization(model, QuantizationConfig()) == 0
    assert apply_quantization(model, QuantizationConfig(enabled=True, linear=False)) == 0
    assert type(model[0]) is nn.Linear
    assert "forward" not in vars(model[0])


@pytest.mark.parametrize("format", ["hif8", "e4m3"])
def test_fp8_preserves_weights_and_filters_canonical_names(format):
    pytest.importorskip("torchao_ascend" if find_spec("torchao_ascend") else "torchao_npu")
    experts = GroupedMLP(2, False, MoEConfig(hidden_size=64, moe_ffn_hidden_size=128))
    model = nn.ModuleDict({
        "dense": nn.Linear(64, 128),
        "experts": experts,
        "excluded": nn.Linear(64, 128),
        "lm_head": nn.Linear(64, 128),
        "gate": nn.Linear(64, 128),
        "unaligned": nn.Linear(63, 128),
    })
    fqn_map = ModelFQNMap(modules={f"layers.0.{name}": name for name in model}, parameters={})
    config = QuantizationConfig(
        enabled=True, format=format, include_fqns=["layers.0.*"], exclude_fqns=["**.excluded"],
    )
    before = model.state_dict()
    parameters = {name: id(p) for name, p in model.named_parameters()}
    assert apply_quantization(model, config, model_fqn_map=fqn_map) == 2
    assert parameters == {name: id(p) for name, p in model.named_parameters()}
    assert before.keys() == model.state_dict().keys()
    model.load_state_dict(before, strict=True)
    for name in ("excluded", "lm_head", "gate", "unaligned"):
        assert type(model[name]) is nn.Linear and "forward" not in vars(model[name])

    if format == "hif8":
        from torchao.hifloat8 import HiFloat8GMM, HiFloat8Linear

        assert isinstance(model["dense"], HiFloat8Linear)
        assert model["dense"].config.grad_dst_type_max == 224
        assert isinstance(experts.fc1_linear.grouped_gemm, HiFloat8GMM)
        assert isinstance(experts.fc2_linear.grouped_gemm, HiFloat8GMM)
    else:
        assert model["dense"]._quant_config.block_size == 32
        assert experts.fc1_linear.grouped_gemm.recipe is model["dense"]._quant_config
        assert experts.fc2_linear.grouped_gemm.recipe is model["dense"]._quant_config


def test_virtual_experts_rejected_before_dense_conversion():
    experts = GroupedMLP(2, False, MoEConfig(hidden_size=64, moe_ffn_hidden_size=128))
    experts.config.moe_virtual_expert_load_balance = True
    model = nn.Sequential(nn.Linear(64, 128), experts)
    with pytest.raises(ValueError, match="virtual weight banks"):
        apply_quantization(model, QuantizationConfig(enabled=True))
    assert "forward" not in vars(model[0])
