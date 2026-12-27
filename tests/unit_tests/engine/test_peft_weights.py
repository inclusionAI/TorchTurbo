"""Tests for merging PEFT weights into HF exports."""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from torchturbo.engine.peft.weights import (
    compute_dora_magnitude,
    get_effective_weight,
    merge_lora_linear,
)


class LinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(3, 2, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


def test_merge_lora_linear_matches_peft_dora_merge() -> None:
    model = get_peft_model(
        LinearModel(),
        LoraConfig(
            r=2,
            lora_alpha=3,
            target_modules=["linear"],
            use_dora=True,
        ),
    )
    layer = model.base_model.model.linear
    with torch.no_grad():
        layer.lora_A["default"].weight.normal_()
        layer.lora_B["default"].weight.normal_()
        layer.lora_magnitude_vector["default"].weight.uniform_(0.5, 2.0)

    base_weight = layer.base_layer.weight.detach().clone()
    expected = layer.lora_variant["default"].merge_safe(
        layer, "default", base_weight.clone()
    )

    actual = merge_lora_linear(base_weight, layer, "weight")

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(base_weight, layer.base_layer.weight)


def test_compute_dora_magnitude_matches_peft_initialization() -> None:
    model = get_peft_model(
        LinearModel(),
        LoraConfig(
            r=2,
            lora_alpha=3,
            target_modules=["linear"],
            init_lora_weights=False,
            use_dora=True,
        ),
    )
    layer = model.base_model.model.linear

    actual = compute_dora_magnitude(layer, "default")

    torch.testing.assert_close(
        actual,
        layer.lora_magnitude_vector["default"].weight,
    )


def test_get_effective_weight_plain_linear_passthrough() -> None:
    linear = nn.Linear(3, 2, bias=False)
    assert get_effective_weight(linear) is linear.weight


def test_get_effective_weight_keeps_adapter_in_graph() -> None:
    model = get_peft_model(
        LinearModel(),
        LoraConfig(r=2, lora_alpha=3, target_modules=["linear"]),
    )
    layer = model.base_model.model.linear
    # Non-zero B so the adapter actually changes the effective weight.
    with torch.no_grad():
        layer.lora_A["default"].weight.normal_()
        layer.lora_B["default"].weight.normal_()

    # Numerics are covered by test_merge_lora_linear_matches_peft_dora_merge;
    # this only guards the autograd contract: the returned tensor must carry
    # gradients to the adapters (the pre-fix .weight read left them at None).
    get_effective_weight(layer).sum().backward()
    assert layer.lora_A["default"].weight.grad is not None
    assert layer.lora_B["default"].weight.grad is not None

    # After merge the delta folds into the base weight, so the effective
    # weight is exactly the merged base weight.
    model.merge_adapter()
    assert get_effective_weight(layer) is layer.base_layer.weight


def test_effective_weight_tracks_peft_adapter_selection() -> None:
    torch.manual_seed(17)
    config = LoraConfig(
        r=2, lora_alpha=3, target_modules=["linear"], init_lora_weights=False
    )
    model = get_peft_model(LinearModel(), config)
    model.add_adapter("second", config)
    layer = model.base_model.model.linear
    inputs = torch.eye(3)

    def check() -> None:
        torch.testing.assert_close(get_effective_weight(layer).T.clone(), model(inputs))

    check()
    model.set_adapter("second")
    check()
    layer.set_adapter(["default", "second"])
    check()
    model.set_adapter("default")
    with model.disable_adapter():
        check()
    check()
    model.merge_adapter()
    check()
    with model.disable_adapter():
        # Read the effective weight first, before PEFT's forward can unmerge it.
        check()


def test_effective_weight_matches_dora_gradients() -> None:
    torch.manual_seed(18)
    model = get_peft_model(
        LinearModel(),
        LoraConfig(
            r=2, target_modules=["linear"], use_dora=True, init_lora_weights=False
        ),
    )
    layer = model.base_model.model.linear
    inputs = torch.randn(4, 3, requires_grad=True)
    params = [inputs, *(p for p in layer.parameters() if p.requires_grad)]
    expected = model(inputs)
    actual = inputs @ get_effective_weight(layer).T
    torch.testing.assert_close(actual, expected)
    ref_grads = torch.autograd.grad(expected.square().sum(), params)
    grads = torch.autograd.grad(actual.square().sum(), params)
    for grad, ref in zip(grads, ref_grads):
        torch.testing.assert_close(grad, ref, atol=1e-5, rtol=1e-5)
