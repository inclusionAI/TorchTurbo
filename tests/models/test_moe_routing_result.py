"""Contracts for the router's dense weights and compact expert IDs."""

from types import SimpleNamespace

import pytest
import torch

from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.module import ModuleSpec
from torchturbo.models.modules.moe.moe_layer import MoELayer, MoESubmodules
from torchturbo.models.modules.moe.router import TopKRouter
from torchturbo.models.modules.moe.utils import topk_softmax_with_capacity


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("hash_routing", [False, True])
def test_topk_result_packs_weights_map_and_expert_ids(
    score_function: str, grouped: bool, hash_routing: bool
) -> None:
    generator = torch.Generator().manual_seed(71)
    logits = torch.randn(17, 512, generator=generator, requires_grad=True)
    hash_table = torch.stack([torch.randperm(512, generator=generator)[:8] for _ in range(17)])
    probs, routing_map, expert_indices = topk_softmax_with_capacity(
        logits, 8, use_pre_softmax=True,
        num_groups=8 if grouped else None,
        group_topk=4 if grouped else None,
        scaling_factor=2.5, score_function=score_function,
        expert_bias=torch.linspace(-0.01, 0.01, 512),
        use_hash_routing=hash_routing, hash_table=hash_table,
        input_ids=torch.arange(17),
    )
    assert probs.shape == routing_map.shape == (17, 512)
    assert routing_map.sum(dim=-1).tolist() == [8] * 17

    expected_indices = routing_map.nonzero(as_tuple=True)[1].reshape(17, 8)
    assert expert_indices.shape == (17, 8)
    if hash_routing:
        torch.testing.assert_close(
            expert_indices.sort(-1).values, hash_table.sort(-1).values,
        )

    selected_ids = expert_indices
    order = selected_ids.sort(-1).indices
    selected = probs.gather(1, selected_ids).gather(1, order)
    expected = probs.masked_select(routing_map).reshape(17, 8)
    torch.testing.assert_close(selected_ids.gather(1, order), expected_indices)
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)

    upstream = torch.randn(17, 8, generator=generator)
    selected_grad = torch.autograd.grad((selected * upstream).sum(), logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad((expected * upstream).sum(), logits)[0]
    torch.testing.assert_close(selected_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid"])
def test_router_selected_weights_preserve_aux_and_z_loss_gradients(score_function: str) -> None:
    torch.manual_seed(42)
    router = TopKRouter(MoEConfig(
        hidden_size=16, num_moe_experts=32, moe_router_topk=4,
        moe_router_score_function=score_function, moe_router_pre_softmax=True,
        moe_router_enable_expert_bias=True, moe_aux_loss_coeff=0.1,
        moe_z_loss_coeff=0.01, params_dtype=torch.float32,
    ))
    torch.nn.init.normal_(router.weight, std=0.1)
    hidden = torch.randn(3, 2, 16, requires_grad=True)
    probs, routing_map, expert_indices, logits = router(hidden)
    assert probs.shape == routing_map.shape == (6, 32)
    assert expert_indices.shape == (6, 4)
    assert logits.shape == (3, 2, 32)

    selected = probs.gather(1, expert_indices)
    upstream = torch.randn_like(selected)
    (selected * upstream).sum().backward()
    assert hidden.grad is not None
    assert router.weight.grad is not None


@pytest.mark.parametrize(
    ("virtual_experts", "message"),
    [(True, "MoonEP"), (False, "requires moe.token_dispatcher")],
)
def test_mega_moe_rejects_flex_before_initializing_layer(virtual_experts, message):
    config = MoEConfig(
        expert_model_parallel_size=2,
        moe_token_dispatcher_type="flex",
        moe_virtual_expert_load_balance=virtual_experts,
    )
    config.mega_moe.enable = True
    with pytest.raises(ValueError, match=message):
        MoELayer(config, ep_group=None)


class CustomRouter(TopKRouter):
    def forward(self, hidden, input_ids, padding_mask, accumulate_tokens_per_expert):
        return super().forward(hidden, input_ids, padding_mask, accumulate_tokens_per_expert)

    def routing(self, logits, input_ids, padding_mask, accumulate_tokens_per_expert):
        return super().routing(logits, input_ids, padding_mask, accumulate_tokens_per_expert)


def test_megakernel_uses_model_router_once(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    config = MoEConfig(hidden_size=4, moe_ffn_hidden_size=4, num_moe_experts=8, moe_router_topk=2,
                       gated_linear_unit=True, activation_func=torch.nn.functional.silu, params_dtype=torch.float32)
    config.mega_moe.enable = True
    group = object()
    layer = MoELayer(config, group, MoESubmodules(experts=ModuleSpec(module=GroupedMLP)))

    def mega_moe(hidden_states, weights, mask, *, expert_weights, context, expert_indices=None, training=True):
        assert context is layer.experts.context
        assert context.ep_group is group
        assert expert_weights[0].shape == (4, 4, 8)
        assert weights.shape == mask.shape == (3, 8)
        return weights.gather(1, expert_indices)

    monkeypatch.setattr(
        "torchturbo.models.modules.moe.experts.ops", SimpleNamespace(mega_moe=mega_moe),
    )
    layer.router = CustomRouter(config)
    torch.nn.init.normal_(layer.router.weight)
    hidden = torch.randn(3, 1, 4, requires_grad=True)
    observed_shapes = []
    layer.router.register_forward_hook(lambda module, args, result: observed_shapes.append(result[0].shape))

    reference = TopKRouter(config)
    reference.load_state_dict(layer.router.state_dict())
    dense, _, ids, logits = reference(hidden)
    weights, actual_logits = layer(hidden)
    assert observed_shapes == [(3, 8)]
    torch.testing.assert_close(actual_logits, logits.reshape(-1, config.num_moe_experts))
    selected = dense.gather(1, ids)
    torch.testing.assert_close(weights, selected)
    upstream = torch.randn_like(weights)
    expected = torch.autograd.grad(selected, (hidden, reference.weight), upstream)
    actual = torch.autograd.grad(weights, (hidden, layer.router.weight), upstream)
    for observed, wanted in zip(actual, expected):
        torch.testing.assert_close(observed, wanted)


@pytest.mark.parametrize("wrapped_spec", [False, True])
def test_mega_moe_selects_grouped_subclass_without_changing_parameters(monkeypatch, wrapped_spec):
    from dataclasses import replace

    from torchturbo.engine.config import MegaMoEConfig
    from torchturbo.models.modules.moe.experts import MegaMoeGMM

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    config = MoEConfig(
        hidden_size=4, moe_ffn_hidden_size=4, num_moe_experts=8, moe_router_topk=2,
        gated_linear_unit=True, activation_func=torch.nn.functional.silu, params_dtype=torch.float32,
    )
    expert_spec = ModuleSpec(module=GroupedMLP) if wrapped_spec else GroupedMLP
    submodules = MoESubmodules(experts=expert_spec)
    group = object()
    native = MoELayer(config, group, submodules)
    fused = MoELayer(replace(config, mega_moe=MegaMoEConfig(enable=True)), group, submodules)
    assert type(native.experts) is GroupedMLP
    assert type(fused.experts) is MegaMoeGMM
    assert submodules.experts is expert_spec
    if wrapped_spec:
        assert expert_spec.module is GroupedMLP
    assert list(native.state_dict()) == list(fused.state_dict())
    with torch.no_grad():
        for parameter in native.parameters():
            parameter.normal_()
    fused.load_state_dict(native.state_dict(), strict=True)
    for name, parameter in fused.named_parameters():
        torch.testing.assert_close(parameter, native.get_parameter(name))
    assert set(fused.experts.get_muon_parameter_specs()) == {"fc1_linear.weight", "fc2_linear.weight"}
