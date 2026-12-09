"""NPU training checks for independently selected gradient precision."""

import copy
import itertools

import pytest
import torch
pytest.importorskip("torch_npu")
pytest.importorskip("torchao_npu")
from torchturbo.engine.config import QuantizationConfig
from torchturbo.quantization.modules import apply_quantization
from torchturbo.ops.providers.npu.quantized_grouped_matmul import TorchAONpuQuantizedGroupedMatmul
from torchao_npu.ops.npu import mx_grouped_matmul


def assert_close_relative(actual, expected, tolerance=0.07):
    error = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
    assert error.item() < tolerance


@pytest.mark.parametrize("dgrad,wgrad", list(itertools.product([False, True], repeat=2)))
@pytest.mark.parametrize("tokens", [0, 32, 34, 128])
@pytest.mark.parametrize("format", ["e4m3", "hif8"])
def test_linear_switches(dgrad, wgrad, tokens, format):
    torch.manual_seed(42)
    reference = torch.nn.Sequential(torch.nn.Linear(64, 128)).to("npu", torch.bfloat16)
    model = copy.deepcopy(reference)
    identities = {n: id(p) for n, p in model.named_parameters()}
    converted = apply_quantization(
        model, QuantizationConfig(enabled=True, format=format, dgrad=dgrad, wgrad=wgrad)
    )
    assert converted == 1
    if format == "e4m3":
        assert model[0]._quant_config.quant_format == "E4M3"
    else:
        assert model[0].config.input_dst_type_max == 15
        assert model[0].config.weight_dst_type_max == 15
        assert model[0].config.grad_dst_type_max == 224
    assert identities == {n: id(p) for n, p in model.named_parameters()}
    x = torch.randn(tokens, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    output = model(x)
    expected = reference(xr)
    grad = torch.randn_like(output)
    output.backward(grad)
    expected.backward(grad)
    for a, b in [(output, expected), (x.grad, xr.grad), (model[0].weight.grad, reference[0].weight.grad)]:
        assert_close_relative(a, b)
    if not dgrad:
        torch.testing.assert_close(x.grad, xr.grad, rtol=0, atol=0)
    if not wgrad:
        torch.testing.assert_close(model[0].weight.grad, reference[0].weight.grad, rtol=0, atol=0)


@pytest.mark.parametrize("dgrad,wgrad", list(itertools.product([False, True], repeat=2)))
@pytest.mark.parametrize("trans_b", [False, True])
def test_grouped_switches(dgrad, wgrad, trans_b):
    torch.manual_seed(42)
    x = torch.randn(48, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    shape = (3, 128, 64) if trans_b else (3, 64, 128)
    w = torch.randn(shape, device="npu", dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    wr = w.detach().clone().requires_grad_()
    counts = torch.tensor([17, 0, 31], device="npu", dtype=torch.int64)
    groups = counts
    group_list_type = 1
    output = TorchAONpuQuantizedGroupedMatmul()(
        x, w, counts, format="e4m3", trans_b=trans_b, dgrad=dgrad, wgrad=wgrad,
    )
    matrices = wr.transpose(1, 2) if trans_b else wr
    expected = torch.cat([
        xr[:17] @ matrices[0], xr[17:17] @ matrices[1], xr[17:] @ matrices[2],
    ])
    grad = torch.randn_like(output)
    output.backward(grad)
    expected.backward(grad)
    for a, b in [(output, expected), (x.grad, xr.grad), (w.grad, wr.grad)]:
        assert_close_relative(a, b)
    assert torch.count_nonzero(w.grad[1]).item() == 0
    if not dgrad:
        expected_dx = mx_grouped_matmul(
            [grad], [matrices.detach().transpose(1, 2)], group_list=groups,
            group_list_type=group_list_type,
        )[0]
        torch.testing.assert_close(x.grad, expected_dx, rtol=0, atol=0)
    if not wgrad:
        expected_dw = mx_grouped_matmul(
            [x.detach().t()], [grad], group_list=groups, group_type=2,
            group_list_type=group_list_type,
        )[0]
        if trans_b:
            expected_dw = expected_dw.transpose(1, 2)
        torch.testing.assert_close(w.grad, expected_dw, rtol=0, atol=0)


def test_conversion_checkpoint_names_and_selection():
    from torchturbo.engine.model_fqn import ModelFQNMap

    model = torch.nn.ModuleDict({
        "projection": torch.nn.Linear(64, 128),
        "excluded": torch.nn.Linear(64, 128),
        "lm_head": torch.nn.Linear(64, 128),
        "unaligned": torch.nn.Linear(63, 128),
    })
    checkpoint = copy.deepcopy(model.state_dict())
    parameters = {name: id(value) for name, value in model.named_parameters()}
    fqn_map = ModelFQNMap(
        modules={
            "layers.0.projection": "projection",
            "layers.0.excluded": "excluded",
            "lm_head": "lm_head",
            "layers.0.unaligned": "unaligned",
        },
        parameters={},
    )
    count = apply_quantization(
        model,
        QuantizationConfig(
            enabled=True, include_fqns=["layers.*"], exclude_fqns=["*.excluded"],
        ),
        model_fqn_map=fqn_map,
    )
    assert count == 1
    assert "_quant_config" in vars(model["projection"])
    assert "_quant_config" not in vars(model["excluded"])
    assert "_quant_config" not in vars(model["lm_head"])
    assert "_quant_config" not in vars(model["unaligned"])
    assert parameters == {name: id(value) for name, value in model.named_parameters()}
    assert checkpoint.keys() == model.state_dict().keys()
    model.load_state_dict(checkpoint, strict=True)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, checkpoint[name], rtol=0, atol=0)


@pytest.mark.parametrize("format", ["e4m3", "hif8"])
def test_lora_keeps_adapter_branch_and_frozen_base(format):
    peft = pytest.importorskip("peft")
    torch.manual_seed(42)
    model = peft.get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(64, 128)),
        peft.LoraConfig(r=8, lora_alpha=8, target_modules=["0"], init_lora_weights=False),
    ).to("npu", torch.bfloat16)
    reference = copy.deepcopy(model)
    parameters = {name: id(p) for name, p in model.named_parameters()}
    assert apply_quantization(model, QuantizationConfig(enabled=True, format=format)) == 1
    layer = model.base_model.model[0]
    assert ("_quant_config" if format == "e4m3" else "config") in vars(layer.base_layer)
    assert "_quant_config" not in vars(layer.lora_A["default"])
    assert "_quant_config" not in vars(layer.lora_B["default"])
    assert not layer.base_layer.weight.requires_grad
    assert parameters == {name: id(p) for name, p in model.named_parameters()}
    x = torch.randn(32, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    y, yr = model(x), reference(xr)
    grad = torch.randn_like(y)
    y.backward(grad)
    yr.backward(grad)
    assert_close_relative(y, yr)
    assert_close_relative(x.grad, xr.grad)
    for (name, p), (ref_name, rp) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == ref_name
        if p.requires_grad:
            torch.testing.assert_close(p.grad, rp.grad, rtol=0, atol=0)
        else:
            assert p.grad is None


@pytest.mark.parametrize("format", ["e4m3", "hif8"])
def test_other_dense_model_training(format):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, attn_implementation="eager",
    )
    model = LlamaForCausalLM(config).to("npu", torch.bfloat16)
    reference = copy.deepcopy(model)
    assert apply_quantization(model, QuantizationConfig(enabled=True, format=format, moe=False)) > 0
    tokens = torch.randint(0, 256, (2, 32), device="npu")
    loss = model(input_ids=tokens, labels=tokens).loss
    expected = reference(input_ids=tokens, labels=tokens).loss
    loss.backward()
    expected.backward()
    assert torch.isfinite(loss)
    assert abs((loss - expected).item()) / expected.item() < 0.02
    assert all(
        torch.isfinite(p.grad).all().item()
        for p in model.parameters() if p.grad is not None
    )


@pytest.mark.parametrize("format", ["e4m3", "hif8"])
def test_expert_lora_uses_fp8_base_and_preserves_adapter_gradients(monkeypatch, format):
    import importlib
    from torchturbo.engine.peft.lora import GroupedMLPLoRA
    from torchturbo.models.modules.moe.experts import GroupedMLP
    from torchturbo.models.modules.moe.moe_config import MoEConfig
    from torchturbo.ops import OpPolicy, get_or_create_ops
    from torchturbo.runtime.npu import NpuRuntime

    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    get_or_create_ops(device_runtime=NpuRuntime(), default_policy=OpPolicy.AUTO)
    torch.manual_seed(42)
    base = GroupedMLP(
        num_local_experts=3, use_te=False,
        config=MoEConfig(
            hidden_size=64, moe_ffn_hidden_size=128, gated_linear_unit=True,
            activation_func=torch.nn.functional.silu, params_dtype=torch.bfloat16,
        ),
    ).to("npu")
    with torch.no_grad():
        base.fc1_linear.weight.normal_(std=0.02)
        base.fc2_linear.weight.normal_(std=0.02)
    base.requires_grad_(False)
    model = GroupedMLPLoRA(base, "default", r=8, lora_alpha=8).to("npu")
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.normal_(std=0.02)
    reference = copy.deepcopy(model)
    import torchao.quantization as ao_quantization
    original_quantize = ao_quantization.quantize_
    conversions = []

    def record_quantize(module, config, **kwargs):
        conversions.append(type(config).__name__)
        return original_quantize(module, config, **kwargs)

    monkeypatch.setattr(ao_quantization, "quantize_", record_quantize)
    assert apply_quantization(model, QuantizationConfig(enabled=True, format=format)) == 1
    assert conversions == ["GroupedMLPConfig" if format == "e4m3" else "HiFloat8Config"]
    assert model.base_layer.quantization_config.backend == "torchao_npu"
    counts = torch.tensor([17, 0, 31], device="npu")
    x = torch.randn(48, 64, device="npu", dtype=torch.bfloat16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    probs = torch.rand(48, device="npu")
    y, _ = model(x, counts, probs)
    yr, _ = reference(xr, counts, probs)
    grad = torch.randn_like(y)
    y.backward(grad)
    yr.backward(grad)
    # Two quantized GEMMs and the gated activation compound rounding error.
    assert_close_relative(y, yr, tolerance=0.14)
    assert_close_relative(x.grad, xr.grad, tolerance=0.14)
    labels = torch.arange(y.shape[0], device=y.device) % y.shape[1]
    loss = torch.nn.functional.cross_entropy(y.float(), labels)
    reference_loss = torch.nn.functional.cross_entropy(yr.float(), labels)
    assert abs((loss - reference_loss).item()) / reference_loss.item() < 0.02
    for (name, param), (ref_name, ref_param) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == ref_name
        if param.requires_grad:
            assert_close_relative(param.grad, ref_param.grad, tolerance=0.14)
        else:
            assert param.grad is None
