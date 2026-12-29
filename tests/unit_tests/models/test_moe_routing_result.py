"""Contracts for dense and compact MoE routing outputs."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from torchturbo.engine.config import MegaKernelConfig
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.experts import GroupedMLP, MegaMoeGMM
from torchturbo.models.modules.moe.moe_layer import MoELayer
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


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("hash_routing", [False, True])
def test_mega_moe_compact_router_preserves_training_outputs(score_function: str, hash_routing: bool) -> None:
    torch.manual_seed(42)
    config = MoEConfig(
        hidden_size=16, num_moe_experts=32, moe_router_topk=4,
        moe_router_score_function=score_function, moe_router_pre_softmax=True,
        moe_router_num_groups=4, moe_router_group_topk=2,
        num_hash_layers=int(hash_routing), vocab_size=6,
        moe_router_enable_expert_bias=True, moe_aux_loss_coeff=0.1,
        moe_z_loss_coeff=0.01, params_dtype=torch.float32,
    )
    reference = TopKRouter(config, layer_number=0)
    router = TopKRouter(replace(config, moe_mega_kernel=MegaKernelConfig(enable=True)), layer_number=0)
    router.load_state_dict(reference.state_dict())
    hidden = torch.randn(3, 2, 16, requires_grad=True)
    input_ids = torch.arange(6).view(3, 2)
    padding_mask = input_ids % 3 == 0
    dense, _, ids, logits = reference(hidden, input_ids, padding_mask)
    probs, routes, expert_indices, actual_logits = router(hidden, input_ids, padding_mask)
    assert probs.shape == expert_indices.shape == (6, 4)
    assert routes is expert_indices
    torch.testing.assert_close(expert_indices.sort(dim=-1).values, ids)
    selected = dense.gather(1, expert_indices)
    torch.testing.assert_close(probs, selected, rtol=0, atol=0)
    torch.testing.assert_close(actual_logits, logits)
    torch.testing.assert_close(router.pop_metrics(), reference.pop_metrics())
    if hash_routing:
        torch.testing.assert_close(expert_indices, reference.tid2eid[input_ids.flatten()])
    else:
        torch.testing.assert_close(router.local_tokens_per_expert, reference.local_tokens_per_expert)

    upstream = torch.randn_like(probs)
    expected = torch.autograd.grad(selected, (hidden, reference.weight), upstream)
    actual = torch.autograd.grad(probs, (hidden, router.weight), upstream)
    for observed, wanted in zip(actual, expected):
        torch.testing.assert_close(observed, wanted, rtol=0, atol=0)


def test_megakernel_uses_model_router_once(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    config = MoEConfig(hidden_size=4, moe_ffn_hidden_size=4, num_moe_experts=8, moe_router_topk=2,
                       gated_linear_unit=True, activation_func=torch.nn.functional.silu, params_dtype=torch.float32)
    config.moe_mega_kernel.enable = True
    group = object()
    layer = MoELayer(config, group)

    def mega_moe(hidden_states, weights, *, expert_weights, context, expert_indices, training=True):
        assert context is layer.experts.context
        assert context.ep_group is group
        assert expert_weights[0].shape == (4, 4, 8)
        assert weights.shape == expert_indices.shape == (3, 2)
        torch.testing.assert_close(expert_indices, ids)
        return weights

    monkeypatch.setattr(
        "torchturbo.models.modules.moe.experts.ops", SimpleNamespace(mega_moe=mega_moe),
    )
    torch.nn.init.eye_(layer.router.weight)
    hidden = torch.tensor([[[1., 2., 0., 3.]], [[3., 1., 0., 2.]], [[1., 2., 3., 0.]]], requires_grad=True)
    observed_shapes = []
    layer.router.register_forward_hook(lambda module, args, result: observed_shapes.append(result[0].shape))

    reference = TopKRouter(replace(config, moe_mega_kernel=MegaKernelConfig()))
    reference.load_state_dict(layer.router.state_dict())
    dense, _, _, logits = reference(hidden)
    ids = logits.reshape(-1, config.num_moe_experts).topk(config.moe_router_topk, dim=-1).indices
    weights, actual_logits = layer(hidden)
    assert observed_shapes == [(3, 2)]
    torch.testing.assert_close(actual_logits, logits.reshape(-1, config.num_moe_experts))
    selected = dense.gather(1, ids)
    torch.testing.assert_close(weights, selected)
    upstream = torch.randn_like(weights)
    expected = torch.autograd.grad(selected, (hidden, reference.weight), upstream)
    actual = torch.autograd.grad(weights, (hidden, layer.router.weight), upstream)
    for observed, wanted in zip(actual, expected):
        torch.testing.assert_close(observed, wanted)


def test_mega_moe_selects_grouped_subclass_without_changing_parameters(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    config = MoEConfig(
        hidden_size=4, moe_ffn_hidden_size=4, num_moe_experts=8, moe_router_topk=2,
        gated_linear_unit=True, activation_func=torch.nn.functional.silu, params_dtype=torch.float32,
    )
    group = object()
    native = MoELayer(config, group)
    fused = MoELayer(replace(config, moe_mega_kernel=MegaKernelConfig(enable=True)), group, use_te=True)
    assert type(native.experts) is GroupedMLP
    assert type(fused.experts) is MegaMoeGMM
    assert not fused.experts.use_te
    assert list(native.state_dict()) == list(fused.state_dict())
    with torch.no_grad():
        for parameter in native.parameters():
            parameter.normal_()
    fused.load_state_dict(native.state_dict(), strict=True)
    for name, parameter in fused.named_parameters():
        torch.testing.assert_close(parameter, native.get_parameter(name))
    assert set(fused.experts.get_muon_parameter_specs()) == {"fc1_linear.weight", "fc2_linear.weight"}
