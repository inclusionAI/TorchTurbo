"""Global-batch router feedback at the final FSDP2 optimizer boundary."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict
from transformers import PretrainedConfig

from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend
from torchturbo.engine.optimizers.expert_bias import install_expert_bias
from torchturbo.engine.backends.fsdp2.optimizers.memory import OptimizerMemoryController
from torchturbo.engine.config import EngineConfig
from torchturbo.engine.core import TorchTurboEngine
from torchturbo.engine.optimizers import MuonRecipe, OptimizersContainer
from torchturbo.models.base import TurboModel
from torchturbo.models.modules.moe.moe_config import MoEConfig as RouterConfig
from torchturbo.models.modules.moe.router import TopKRouter
from torchturbo.parallel import FSDPParallelPlan
from torchturbo.runtime.cpu import CpuRuntime


def _router(experts=4):
    router = TopKRouter(RouterConfig(
        hidden_size=4, num_moe_experts=experts, moe_router_topk=1,
        moe_router_score_function="sigmoid", moe_router_enable_expert_bias=True,
    ))
    with torch.no_grad():
        router.weight.copy_(torch.eye(experts, 4))
    return router


class _TorchDistributedCollectives:
    def all_reduce_sum(self, tensor):
        if dist.is_initialized():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=dist.group.WORLD)


class _RecordingCollectives:
    def __init__(self):
        self.payloads = []

    def all_reduce_sum(self, tensor):
        self.payloads.append(tensor.detach().clone())


def _install(model, rate=1e-4, center=True):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    controller = install_expert_bias(
        model, optimizer,
        update_rate=rate, zero_mean=center,
        collectives=_TorchDistributedCollectives(),
    )
    return optimizer, controller


def test_pending_flag_is_packed_into_one_count_reduction():
    router = _router()
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.001)
    collectives = _RecordingCollectives()
    controller = install_expert_bias(
        router,
        optimizer,
        update_rate=1e-4,
        zero_mean=False,
        collectives=collectives,
    )

    router(torch.eye(4)[:1])
    optimizer.step()

    assert controller is not None
    assert len(collectives.payloads) == 1
    assert collectives.payloads[0].shape == (5,)
    assert collectives.payloads[0][-1].item() == 1


def test_optimizer_expert_bias_update_accepts_backend_neutral_collectives():
    router = _router()
    optimizer, controller = _install(router)
    assert controller is not None
    assert controller._collectives is not None
    router(torch.eye(4)[:1])
    optimizer.step()
    assert not router.get_local_tokens_per_expert().any()


@pytest.mark.parametrize("center", [False, True])
def test_accumulation_skips_padding_and_replay_and_updates_once(center):
    router = _router()
    optimizer, _ = _install(router, center=center)
    data = torch.eye(4)[[0, 1, 2]] * 8
    mask = torch.tensor([False, True, True])
    for _ in range(2):
        router(data, padding_mask=mask)
        router(data, padding_mask=mask, accumulate_tokens_per_expert=False)
    torch.testing.assert_close(router.get_local_tokens_per_expert(), torch.tensor([2., 0., 0., 0.]))
    assert not router.expert_bias.any()
    expected = torch.tensor([-1e-4, 1e-4, 1e-4, 1e-4])
    if center:
        expected -= expected.mean()
    observed = []
    optimizer.register_step_pre_hook(lambda *_: observed.append(router.expert_bias.clone()))
    with patch.object(dist, "all_reduce") as reduce:
        optimizer.step()
        optimizer.step()
    reduce.assert_called_once()
    for bias in observed:
        torch.testing.assert_close(bias, expected, atol=1e-10, rtol=0)
    assert not router.local_tokens_per_expert.any()


@pytest.mark.parametrize("center", [False, True])
def test_zero_rate_skips_counting_and_collectives(center):
    router = _router()
    optimizer, controller = _install(router, rate=0, center=center)
    assert (controller is not None) == center
    initial = torch.arange(4, dtype=torch.float32)
    router.expert_bias.copy_(initial)
    with patch.object(dist, "all_reduce") as reduce:
        router(torch.eye(4))[-1].sum().backward()
        optimizer.step()
    reduce.assert_not_called()
    assert "local_tokens_per_expert" not in router._buffers
    torch.testing.assert_close(router.expert_bias, initial - initial.mean() if center else initial)


def test_no_biased_routers_register_no_hooks():
    model = nn.Linear(4, 4)
    optimizer, controller = _install(model)
    assert controller is None
    assert not optimizer._optimizer_step_pre_hooks
    assert not model._forward_hooks


@pytest.mark.parametrize("rate", [0, 1e-4])
def test_dcp_initialization_eval_and_suspension_preserve_bias(rate):
    router = _router()
    optimizer, controller = _install(router, rate)
    memory = OptimizerMemoryController(
        optimizer,
        CpuRuntime(),
        expert_bias_controller=controller,
    )
    initial = torch.arange(4, dtype=torch.float32)
    router.expert_bias.copy_(initial)
    with patch.object(dist, "all_reduce") as reduce:
        get_optimizer_state_dict(router, optimizer)
        router.eval()
        with torch.no_grad():
            router(torch.eye(4))
        router.train()
        with torch.no_grad():
            router(torch.eye(4))
        optimizer.step()
        memory.offload()
        router(torch.eye(4))
        with pytest.raises(RuntimeError, match="suspended"):
            optimizer.step()
        memory.restore()
        optimizer.step()
    assert "local_tokens_per_expert" not in router._buffers
    reduce.assert_not_called()
    torch.testing.assert_close(router.expert_bias, initial)


def test_resume_restores_bias_without_transient_counts():
    router = _router()
    optimizer, _ = _install(router)
    with patch.object(dist, "all_reduce"):
        router(torch.eye(4)[:1])
        optimizer.step()
        saved = {key: value.clone() for key, value in router.state_dict().items()}
        assert "expert_bias" in saved
        assert "local_tokens_per_expert" not in saved
        restored = _router()
        restored.load_state_dict(saved)
        resumed_optimizer, _ = _install(restored)
        for model, opt in ((router, optimizer), (restored, resumed_optimizer)):
            model(torch.eye(4)[2:])
            opt.step()
    torch.testing.assert_close(restored.expert_bias, router.expert_bias, atol=0, rtol=0)


class _RoutedModel(TurboModel, nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.router = _router()
        self.other = _router(2).requires_grad_(False)
        self.projection = nn.Linear(4, 4)

    def get_optimizer_recipe(self, optimizer_name):
        return MuonRecipe({})

    def forward(self, inputs, use_router):
        # All ranks run the model. One skips routing entirely.
        loss = self.projection(inputs).square().mean()
        logits = self.router(inputs)[-1] if use_router else self.router.gating(inputs)
        return loss + logits.square().mean()


def _distributed_step(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=4, init_method=f"file://{path}",
        timeout=timedelta(seconds=45),
    )
    try:
        for managed in (False, True):
            torch.manual_seed(7)
            engine = object.__new__(TorchTurboEngine)
            engine.config = EngineConfig.from_dict({
                "moe": {"expert_bias_update_rate": 1e-4, "expert_bias_zero_mean": True},
                "optimizer": {"name": "muon", "muon": {"lr": 1e-3, "weight_decay": 0.1}}
                if managed else {},
            })
            engine.backend = FSDP2Backend(engine.config, CpuRuntime())
            model = engine.backend.prepare_model(
                _RoutedModel(), FSDPParallelPlan(sp_size=2, ep_size=2)
            )
            engine.model = model
            optimizer = engine.prepare_optimizer(**({} if managed else {"lr": 0.001, "weight_decay": 0.1}))
            assert isinstance(optimizer, OptimizersContainer) == managed
            if managed:
                children = tuple(optimizer)
                assert children[0]._optimizer_step_pre_hooks
                assert all(
                    not child._optimizer_step_pre_hooks for child in children[1:]
                )
            inputs = torch.eye(4)[rank].repeat(max(3 - rank, 1), 1) * 8
            for _ in range(2):
                model(inputs, rank != 3).backward()
            assert not model.router.expert_bias.any()
            with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
                optimizer.step()
            reductions = [call for call in reduce.call_args_list if call.args[0].shape == (7,)]
            assert len(reductions) == 1
            assert reductions[0].args[0][-1].item() == 1
            assert reductions[0].kwargs["group"] is engine.backend._world_mesh.get_group()
            expected = torch.tensor([-1e-4, -1e-4, 1e-4, 1e-4])
            torch.testing.assert_close(model.router.expert_bias, expected, rtol=0, atol=1e-9)
            assert not model.router.get_local_tokens_per_expert().any()
            assert not model.other.expert_bias.any()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
def test_world_reduction_with_empty_rank_and_mixed_expert_counts(tmp_path):
    mp.spawn(_distributed_step, args=(str(tmp_path / "init"),), nprocs=4, join=True)
