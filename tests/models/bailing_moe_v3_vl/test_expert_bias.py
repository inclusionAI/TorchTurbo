"""RC1 load-feedback semantics at the outer optimizer step boundary."""

from unittest.mock import patch

import torch
from torch import nn

from torchturbo.models.bailing_moe_v3_vl.optimizer_recipe import register_expert_bias_update
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.router import TopKRouter


def make_router():
    return TopKRouter(MoEConfig(
        hidden_size=4, num_moe_experts=4, moe_router_topk=1,
        moe_router_score_function="sigmoid", moe_router_enable_expert_bias=True,
    ))


def set_counts(router, values):
    router.register_buffer(
        "local_tokens_per_expert", torch.tensor(values, dtype=torch.float32),
        persistent=False,
    )


def test_global_load_feedback_precedes_optimizer_and_resets_counts():
    router = make_router()
    with torch.no_grad():
        router.expert_bias.fill_(0.25)
    set_counts(router, [9, 0, 0, 0])
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)
    register_expert_bias_update(router, optimizer)
    observed = []
    optimizer.register_step_pre_hook(
        lambda *args: observed.append(router.expert_bias.clone())
    )

    def reduce(counts, **kwargs):
        # Other DP/SP ranks overturn the locally underloaded second expert.
        counts.add_(torch.tensor([[0., 5., 2., 0.]]))

    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.all_reduce", side_effect=reduce,
    ) as reduction:
        optimizer.step()
    expected = torch.tensor([-1e-4, -1e-4, 1e-4, 1e-4])
    torch.testing.assert_close(observed[0], expected, atol=2e-8, rtol=0)
    reduction.assert_called_once()
    assert router.local_tokens_per_expert.count_nonzero() == 0


def test_microbatches_accumulate_once_and_skip_padding_and_recomputation():
    router = make_router()
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)
    register_expert_bias_update(router, optimizer)
    logits = torch.tensor([[8., 0., 0., 0.], [8., 0., 0., 0.], [0., 8., 0., 0.]])
    padding_mask = torch.tensor([False, True, False])
    for _ in range(2):
        router.routing(logits, padding_mask=padding_mask)
        router.routing(logits, padding_mask=padding_mask, accumulate_tokens_per_expert=False)
    torch.testing.assert_close(router.local_tokens_per_expert, torch.tensor([2., 2., 0., 0.]))
    assert router.expert_bias.count_nonzero() == 0
    optimizer.step()
    torch.testing.assert_close(router.expert_bias, torch.tensor([-1e-4, -1e-4, 1e-4, 1e-4]))
    # No new records must not apply the preceding batch's load feedback twice.
    previous = router.expert_bias.clone()
    optimizer.step()
    torch.testing.assert_close(router.expert_bias, previous)


def test_all_routers_share_one_reduction_including_an_unused_layer():
    routers = nn.ModuleList([make_router(), make_router()])
    set_counts(routers[0], [3, 1, 0, 0])
    optimizer = torch.optim.SGD(routers.parameters(), lr=0.1)
    register_expert_bias_update(routers, optimizer)
    with patch("torch.distributed.is_initialized", return_value=True), patch(
        "torch.distributed.all_reduce",
    ) as reduction:
        optimizer.step()
    assert reduction.call_args.args[0].shape == (2, 4)
    reduction.assert_called_once()
    torch.testing.assert_close(routers[0].expert_bias, torch.tensor([-1e-4, 0., 1e-4, 1e-4]) - 2.5e-5)
    assert routers[1].expert_bias.count_nonzero() == 0


def test_resume_restores_bias_without_restoring_transient_counts():
    router = make_router()
    optimizer = torch.optim.SGD(router.parameters(), lr=0.1)
    register_expert_bias_update(router, optimizer)
    set_counts(router, [8, 0, 0, 0])
    optimizer.step()
    saved = {key: value.clone() for key, value in router.state_dict().items()}
    assert "expert_bias" in saved
    assert "local_tokens_per_expert" not in saved
    restored = make_router()
    restored.load_state_dict(saved)
    resumed_optimizer = torch.optim.SGD(restored.parameters(), lr=0.1)
    register_expert_bias_update(restored, resumed_optimizer)
    for model, opt in ((router, optimizer), (restored, resumed_optimizer)):
        set_counts(model, [0, 0, 0, 8])
        opt.step()
    torch.testing.assert_close(restored.expert_bias, router.expert_bias, atol=0, rtol=0)


def test_disabled_expert_bias_registers_no_hook():
    model = nn.Linear(4, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    register_expert_bias_update(model, optimizer)
    assert not optimizer._optimizer_step_pre_hooks
