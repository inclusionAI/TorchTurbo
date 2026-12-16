"""Routing replay must preserve current-model scores and gradients."""

import pytest
import torch
import torch.nn.functional as F

from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.router import TopKRouter
from torchturbo.models.modules.moe.router_replay import RouterReplay
from torchturbo.models.modules.moe.utils import topk_softmax_with_capacity


@pytest.mark.parametrize("score,pre", [
    ("softmax", True), ("softmax", False), ("sigmoid", False), ("sqrtsoftplus", True),
])
@pytest.mark.parametrize("topk", [1, 2])
@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("use_hash", [True, False])
def test_replace_scores_and_gradients(score, pre, topk, compact, use_hash):
    logits = torch.tensor([[4., 3., 2., 1.], [1., 2., 3., 4.]], requires_grad=True)
    ids = torch.tensor([[3, 1], [-1, -1]], dtype=torch.int16)[:, :topk]
    options = dict(
        score_function=score, use_pre_softmax=pre, scaling_factor=1.7,
        expert_bias=torch.tensor([1., 0., 0., -1.]) if pre or score != "softmax" else None,
        num_groups=2, group_topk=1, compact_output=compact,
        use_hash_routing=use_hash, input_ids=torch.arange(2),
        hash_table=torch.tensor([[0, 1], [1, 2]])[:, :topk],
    )
    dynamic = topk_softmax_with_capacity(logits, topk, **options)
    probs, mapping, selected = topk_softmax_with_capacity(
        logits, topk, router_replay=RouterReplay.from_ids(ids, 4), **options,
    )
    for actual, baseline in zip((probs, mapping, selected), dynamic):
        torch.testing.assert_close(actual[1], baseline[1], rtol=0, atol=0)
    chosen = ids[0].long()
    if score == "softmax":
        expected = logits[0].softmax(-1)[chosen] if pre else logits[0, chosen].softmax(-1)
    else:
        activation = logits[0].sigmoid() if score == "sigmoid" else F.softplus(logits[0]).sqrt()
        expected = activation[chosen]
        if topk > 1:
            expected = expected / expected.sum()
    expected = expected * 1.7
    if compact:
        assert torch.equal(mapping, selected)
        assert torch.equal(selected[0], chosen)
        actual = probs[0]
    else:
        assert torch.equal(mapping[0].nonzero().flatten(), chosen.sort().values)
        assert torch.equal(selected[0], chosen.sort().values)
        actual = probs[0, chosen]
    torch.testing.assert_close(actual, expected)
    grad = torch.arange(1, topk + 1, dtype=torch.float32)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits, grad)[0],
        torch.autograd.grad(expected, logits, grad)[0],
    )


@pytest.mark.parametrize("missing", [[], [1], [0, 1, 2]])
@pytest.mark.parametrize("grouped", [False, True])
def test_dynamic_topk_only_visits_missing_rows(monkeypatch, missing, grouped):
    logits = torch.tensor([[5., 4., 2., 1.], [4., 3., 2., 1.], [3., 2., 1., 0.]])
    ids = torch.tensor([[3, 1], [2, 3], [0, 2]])
    expected = ids.clone()
    if missing:
        ids[missing] = -1
        expected[missing] = torch.tensor([0, 1])
    replay = RouterReplay.from_ids(ids, 4)
    original = ids.clone()
    calls = []
    topk = torch.topk

    def capture(scores, *args, **kwargs):
        calls.append(scores.size(0))
        return topk(scores, *args, **kwargs)

    monkeypatch.setattr(torch, "topk", capture)
    _, _, selected = topk_softmax_with_capacity(
        logits, 2, num_groups=2, group_topk=1 if grouped else None,
        compact_output=True, router_replay=replay,
    )
    if missing:
        assert calls and all(size == len(missing) for size in calls)
    else:
        assert not calls
    torch.testing.assert_close(selected, expected)
    torch.testing.assert_close(ids, original)


def test_hash_lookup_only_visits_missing_rows():
    logits = torch.zeros(3, 4)
    ids = torch.tensor([[3, 1], [-1, -1], [0, 2]])
    # Only the missing row has an input ID in the hash table.
    _, _, selected = topk_softmax_with_capacity(
        logits, 2, use_hash_routing=True, hash_table=torch.tensor([[1, 2]]),
        input_ids=torch.tensor([9, 0, 9]), compact_output=True,
        router_replay=RouterReplay.from_ids(ids, 4),
    )
    assert selected.tolist() == [[3, 1], [1, 2], [0, 2]]
    router = TopKRouter(MoEConfig(
        hidden_size=4, num_moe_experts=4, moe_router_topk=2, num_hash_layers=1, vocab_size=4,
    ), layer_number=0)
    router.router_replay = RouterReplay.from_ids(selected, 4)
    assert router.routing(logits)[2].tolist() == [[1, 3], [1, 2], [0, 2]]


def test_replace_counts_final_experts():
    router = TopKRouter(MoEConfig(
        hidden_size=4, num_moe_experts=4, moe_router_topk=2,
        moe_router_score_function="sigmoid", moe_router_enable_expert_bias=True,
        params_dtype=torch.float32,
    ))
    with torch.no_grad():
        router.weight.copy_(torch.eye(4))
    x = torch.tensor([[[4., 3., 2., 1.], [4., 3., 2., 1.]]], requires_grad=True)
    ids = torch.tensor([[3, 1], [-1, -1]])
    _, _, dynamic, _ = router(x, accumulate_tokens_per_expert=False)
    assert dynamic.tolist() == [[0, 1], [0, 1]]

    router.router_replay = RouterReplay.from_ids(ids, 4)
    probs, _, selected, _ = router(x)
    assert selected.tolist() == [[1, 3], [0, 1]]
    assert router.local_tokens_per_expert.tolist() == [1., 2., 0., 1.]
    assert not router.pop_metrics()
    ref_logits = F.linear(x, router.weight).squeeze(0)
    ref = ref_logits.sigmoid().gather(1, selected)
    ref = ref / ref.sum(-1, keepdim=True)
    actual_grad = torch.autograd.grad(probs[:, 1].sum(), (x, router.weight))
    ref_grad = torch.autograd.grad((ref * (selected == 1)).sum(), (x, router.weight))
    torch.testing.assert_close(actual_grad, ref_grad)


@pytest.mark.parametrize("bad", [[-2, -2], [-1, 0], [2, 2], [0, 4]])
def test_direct_invalid_rows(bad):
    ids = torch.tensor([bad])
    with pytest.raises(ValueError, match="distinct"):
        RouterReplay.from_ids(ids, 4)


def test_replay_shape_must_match_tokens_and_topk():
    replay = RouterReplay.from_ids(torch.tensor([[1, 2]]), 4)
    with pytest.raises(ValueError, match="shape"):
        topk_softmax_with_capacity(torch.zeros(2, 4), 2, router_replay=replay)
    with pytest.raises(ValueError, match="shape"):
        topk_softmax_with_capacity(torch.zeros(1, 4), 1, router_replay=replay)


@pytest.mark.parametrize("num_experts", [256, 512])
def test_highest_id_and_zero_are_legal(num_experts):
    ids = torch.tensor([[0], [num_experts - 1], [-1]], dtype=torch.int16)
    logits = torch.zeros(3, num_experts)
    logits[:, 2] = 1
    _, _, indices = topk_softmax_with_capacity(
        logits, 1, router_replay=RouterReplay.from_ids(ids, num_experts),
    )
    assert indices.tolist() == [[0], [num_experts - 1], [2]]


@pytest.mark.parametrize("compact", [True, False])
def test_replaying_dynamic_ids_preserves_padding_and_loss_gradients(compact):
    router = TopKRouter(MoEConfig(
        hidden_size=4, num_moe_experts=4, moe_router_topk=2,
        moe_router_score_function="sigmoid", moe_router_enable_expert_bias=True,
        moe_token_dispatcher_type="flex", moe_virtual_expert_load_balance=compact,
        expert_model_parallel_size=2, moe_aux_loss_coeff=0.2, moe_z_loss_coeff=0.1,
    ))
    x = torch.randn(1, 3, 4, requires_grad=True)
    mask = torch.tensor([[False, False, True]])
    reference = router(x, padding_mask=mask)
    ids = reference[2].masked_fill(mask.reshape(-1, 1), -1)
    counts = router.local_tokens_per_expert.clone()
    metrics = router.pop_metrics()
    router.router_replay = RouterReplay.from_ids(ids, 4)
    replayed = router(x, padding_mask=mask)
    torch.testing.assert_close(replayed, reference)
    torch.testing.assert_close(router.local_tokens_per_expert, counts * 2)
    torch.testing.assert_close(router.pop_metrics(), metrics)
    gradients = [
        torch.autograd.grad(out[0].square().sum(), (x, router.weight))
        for out in (replayed, reference)
    ]
    torch.testing.assert_close(*gradients)


@pytest.mark.parametrize("last", [[1, 2], [-1, -1]])
def test_validated_replace_has_no_scalar_reads(last):
    class CheckOps(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.nonzero.default)
            return func(*args, **(kwargs or {}))

    replay = RouterReplay.from_ids(torch.tensor([[1, 3], last]), 4)
    with CheckOps():
        topk_softmax_with_capacity(torch.zeros(2, 4), 2, router_replay=replay)
