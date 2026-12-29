"""Expert-bias selection and global token feedback."""

import gc
import os
import sys
import weakref
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.router import TopKRouter


def _router(num_experts=3):
    return TopKRouter(MoEConfig(
        hidden_size=2, num_moe_experts=num_experts, moe_router_topk=1,
        moe_router_score_function="sigmoid", moe_router_enable_expert_bias=True,
    ))


@pytest.mark.parametrize("zero_mean", [False, True])
def test_zero_rate_preserves_checkpoint_selection_without_collecting(zero_mean):
    router = _router()
    router.expert_bias.copy_(torch.tensor([0.0, 0.0, 1.5]))
    TopKRouter.pack_expert_bias(router, [router], update_rate=0)
    probs, _, indices = router.routing(torch.tensor([[[1.0, 0.0, -1.0]]]))
    assert indices.item() == 2
    torch.testing.assert_close(probs[0, 2], torch.tensor(-1.0).sigmoid())
    assert router.local_tokens_per_expert is None
    TopKRouter.update_expert_bias(router, update_rate=0, zero_mean=zero_mean)
    expected = [-0.5, -0.5, 1.0] if zero_mean else [0.0, 0.0, 1.5]
    torch.testing.assert_close(router.expert_bias, torch.tensor(expected))


def test_expert_bias_uses_only_training_routes_and_keeps_balanced_experts():
    router = _router()
    router.expert_bias.fill_(0.1)
    TopKRouter.pack_expert_bias(router, [router], update_rate=1e-4)
    router.eval()
    router.routing(torch.tensor([[[0., 0., 1.]]]))
    router.train()
    # Training loads [2, 1, 0] put the second expert exactly at the mean.
    router.routing(torch.tensor([[[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]))
    TopKRouter.update_expert_bias(router, update_rate=1e-4, zero_mean=False)
    torch.testing.assert_close(router.expert_bias, torch.tensor([0.0999, 0.1, 0.1001]))


def test_expert_bias_uses_each_routers_own_expert_mean():
    first, second = _router(2), _router(3)
    model = torch.nn.ModuleList([first, second])
    TopKRouter.pack_expert_bias(model, model, update_rate=1e-4)
    first.routing(torch.tensor([[[1., 0.]]]))
    second.routing(torch.tensor([[[0., 0., 1.], [0., 1., 0.]]]))
    TopKRouter.update_expert_bias(model, update_rate=1e-4, zero_mean=False)
    torch.testing.assert_close(first.expert_bias, torch.tensor([-1e-4, 1e-4]))
    torch.testing.assert_close(second.expert_bias, torch.tensor([1e-4, -1e-4, -1e-4]))


def test_expert_bias_isolated_between_policy_and_reference():
    policy = torch.nn.ModuleList([_router()])
    reference = torch.nn.ModuleList([_router()])
    TopKRouter.pack_expert_bias(policy, policy, update_rate=1e-4)
    policy[0].routing(torch.tensor([[[1., 0., 0.]]]))
    TopKRouter.pack_expert_bias(reference, reference, update_rate=1e-4)
    reference[0].routing(torch.tensor([[[0., 1., 0.]]]))

    TopKRouter.update_expert_bias(policy, update_rate=1e-4, zero_mean=False)
    torch.testing.assert_close(policy[0].expert_bias, torch.tensor([-1e-4, 1e-4, 1e-4]))
    torch.testing.assert_close(reference[0].expert_bias, torch.zeros(3))
    torch.testing.assert_close(reference[0].local_tokens_per_expert, torch.tensor([0., 1., 0.]))

    owner = weakref.ref(reference)
    packed = weakref.ref(TopKRouter._bias_buffers[reference][0][0])
    del reference
    gc.collect()
    assert owner() is None and packed() is None
    assert not policy[0].local_tokens_per_expert.any()


def _run_distributed_feedback(rank, init_file):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        model = torch.nn.ModuleList([_router(), _router()]).bfloat16()
        TopKRouter.pack_expert_bias(model, model, update_rate=1e-4)
        # Global loads are [3, 2, 0] and [0, 2, 0]. The second router has
        # no local forward at all on rank 0.
        logits = torch.zeros(1, 3 - rank, 3)
        logits[..., rank] = 1
        model[0].routing(logits)
        if rank == 1:
            model[1].routing(logits)
        TopKRouter.update_expert_bias(model, update_rate=1e-4, zero_mean=True)
        expected = torch.tensor([[-2., -2., 4.], [2., -4., 2.]]) * (1e-4 / 3)
        for router, bias in zip(model, expected, strict=True):
            torch.testing.assert_close(router.expert_bias, bias, atol=1e-9, rtol=0)
            torch.testing.assert_close(router.local_tokens_per_expert, torch.zeros(3))
        # The next top-k sees the updated bias even without a gradient graph.
        with torch.no_grad():
            assert model[0].routing(torch.zeros(1, 1, 3))[2].item() == 2
        torch.testing.assert_close(model[0].local_tokens_per_expert, torch.zeros(3))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_global_bias_includes_empty_ranks(tmp_path):
    mp.spawn(_run_distributed_feedback, args=(str(tmp_path / "init"),), nprocs=2)
