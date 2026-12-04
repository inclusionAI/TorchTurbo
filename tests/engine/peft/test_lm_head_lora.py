from copy import deepcopy

import pytest
import torch

from torchturbo.engine.peft import apply_peft
from torchturbo.models.modules import LMHead


@pytest.fixture
def head():
    model = torch.nn.Module()
    model.lm_head = LMHead(4, 3)
    config = dict(
        r=2, lora_alpha=3, lora_dropout=0.5, target_modules=["lm_head"],
        lora_bias=True, init_lora_weights=False,
    )
    return apply_peft(model, config).get_base_model().lm_head


@pytest.mark.parametrize("mode", ["active", "merged", "disabled_after_merge"])
def test_detached_head_matches_peft_with_bias_and_dropout(head, mode):
    if mode != "active":
        head.merge()
    if mode == "disabled_after_merge":
        head.enable_adapters(False)
    head.base_layer.requires_grad_(True)
    reference = deepcopy(head)
    x = torch.randn(5, 4, requires_grad=True)
    rng = torch.get_rng_state()
    expected = reference(x)
    (expected_grad,) = torch.autograd.grad(expected.sum(), x)

    torch.set_rng_state(rng)
    actual = head(x, detach_weight=True)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, expected_grad)
    assert all(param.grad is None for param in head.parameters())
    assert head.merged == reference.merged
    if mode == "disabled_after_merge":
        torch.testing.assert_close(head.base_layer.weight, reference.base_layer.weight)
        torch.testing.assert_close(head.base_layer.bias, reference.base_layer.bias)


def test_detached_head_routes_mixed_batch(head):
    head.eval()
    head.base_layer.requires_grad_(True)
    x = torch.randn(2, 4)
    expected = torch.cat([head(x[:1]), head.base_layer(x[1:])])
    actual = head(x, adapter_names=["default", "__base__"], detach_weight=True)

    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad
