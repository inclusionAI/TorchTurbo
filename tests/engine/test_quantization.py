"""FP8 module selection, conversion and checkpoint contracts."""

from importlib.util import find_spec

import pytest
import torch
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
def test_fp8_preserves_weights_and_filters_canonical_names(format, monkeypatch):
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

    def check_weight(hidden, weight, offsets):
        if format == "e4m3":
            assert weight is fc.weight
        else:
            assert weight.shape == (2, fc.in_features, fc.out_features)
        return hidden @ weight.view(2, fc.in_features, fc.out_features)[0]

    for fc in (experts.fc1_linear, experts.fc2_linear):
        monkeypatch.setattr(fc.grouped_gemm, "forward", check_weight)
        hidden = torch.ones(3, fc.in_features, dtype=fc.weight.dtype)
        fc(hidden, torch.tensor([3, 0])).sum().backward()
        assert fc.weight.grad is not None
        assert fc.weight.grad[fc.in_features:].count_nonzero() == 0


def test_virtual_experts_rejected_before_dense_conversion():
    experts = GroupedMLP(2, False, MoEConfig(hidden_size=64, moe_ffn_hidden_size=128))
    experts.config.moe_virtual_expert_load_balance = True
    model = nn.Sequential(nn.Linear(64, 128), experts)
    with pytest.raises(ValueError, match="virtual weight banks"):
        apply_quantization(model, QuantizationConfig(enabled=True))
    assert "forward" not in vars(model[0])


def test_ep_fusion_eligibility(monkeypatch):
    from types import SimpleNamespace

    from torchturbo.models.modules.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
    )
    from torchturbo.quantization.ep_fusion import _eligible, _fused_experts
    from torchturbo.quantization.hif8.ep_fusion import _HiFloat8Route
    from torchturbo.quantization.mxfp8.ep_fusion import _MXRoute
    from torchturbo.runtime.cpu import CpuRuntime

    monkeypatch.setattr(
        "torchturbo.models.modules.moe.token_dispatcher.get_device_runtime", CpuRuntime,
    )
    config = MoEConfig(hidden_size=64, moe_ffn_hidden_size=64, expert_model_parallel_size=8, num_moe_experts=16)
    dispatcher = MoEAlltoAllTokenDispatcher(2, [0, 1], config, None)
    experts = GroupedMLP(2, False, config)
    layer = SimpleNamespace(config=config, token_dispatcher=dispatcher, experts=experts)
    assert not _eligible(layer, nn.Identity, _HiFloat8Route)
    for fc in (experts.fc1_linear, experts.fc2_linear):
        fc.grouped_gemm = nn.Identity()
        fc.grouped_gemm.config = SimpleNamespace()
    assert _eligible(layer, nn.Identity, _HiFloat8Route)
    for obj, attr, value in (
        (layer, "experts", nn.Sequential(experts)),
        (layer, "token_dispatcher", None),
        (config, "moe_apply_probs_on_input", True),
        (dispatcher, "ep_size", 1),
        (dispatcher, "num_local_experts", 33),
        (experts.fc1_linear.grouped_gemm.config, "dgrad", False),
        (experts.fc2_linear.grouped_gemm.config, "wgrad", False),
        (experts.fc2_linear, "grouped_gemm", None),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, value, raising=False)
            assert not _eligible(layer, nn.Identity, _HiFloat8Route)

    recipe = SimpleNamespace(quant_format="E4M3", block_size=32, enable_fsdp_low_precision_all_gather=False)
    for fc in (experts.fc1_linear, experts.fc2_linear):
        fc.grouped_gemm.recipe = recipe
    assert _eligible(layer, nn.Identity, _MXRoute)
    for size, local, supported in (
        (2, 16, True), (4, 32, True), (8, 32, True), (16, 16, True),
        (32, 8, True), (64, 4, True), (128, 2, True), (256, 1, True),
        (1, 32, False), (3, 16, False), (4, 33, False), (8, 0, False),
        (16, 17, False), (16, 32, False), (256, 2, False), (512, 1, False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(dispatcher, "ep_size", size)
            patch.setattr(dispatcher, "num_local_experts", local)
            for route in (_HiFloat8Route, _MXRoute):
                assert _eligible(layer, nn.Identity, route) is supported, (size, local, route)
    with monkeypatch.context() as patch:
        patch.setattr(dispatcher, "ep_size", 2)
        patch.setattr(dispatcher, "num_local_experts", 32)
        assert _eligible(layer, nn.Identity, _HiFloat8Route)
        assert not _eligible(layer, nn.Identity, _MXRoute)
    for attr, value in (("quant_format", "W4A8"), ("block_size", 16), ("enable_fsdp_low_precision_all_gather", True)):
        with monkeypatch.context() as patch:
            patch.setattr(recipe, attr, value)
            assert not _eligible(layer, nn.Identity, _MXRoute)

    def falls_back():
        return _fused_experts(
            dispatcher, experts, torch.ones(8, 64, dtype=torch.bfloat16), None, hcom="", route_type=_HiFloat8Route,
        ) is None

    # A remote empty rank or disagreement about the collective split excludes every rank.
    dispatcher.global_counts = torch.ones(8, 16, dtype=torch.long)
    dispatcher.global_counts[:, -2:] = 0
    assert falls_back()
    dispatcher.num_local_experts = 32
    dispatcher.global_counts = torch.full((8, 256), 1024, dtype=torch.long)
    dispatcher.global_counts[0] *= 16
    assert falls_back()
    experts.fc1_linear.weight.requires_grad_(False)
    assert not _eligible(layer, nn.Identity, _HiFloat8Route)
