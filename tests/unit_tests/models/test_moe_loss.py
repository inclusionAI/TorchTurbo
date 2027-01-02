import logging
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchturbo.engine.metrics import MetricTracker
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.moe_utils import (
    MoEAuxLossAutoScaler,
    compute_routing_scores_for_aux_loss,
    z_loss_func,
)
from torchturbo.models.modules.moe.router import TopKRouter


def _router_config(**kwargs):
    values = {
        "hidden_size": 3,
        "num_moe_experts": 4,
        "perform_initialization": False,
        "moe_aux_loss_coeff": 0.1,
        "moe_router_topk": 2,
        "moe_router_pre_softmax": True,
    }
    values.update(kwargs)
    return MoEConfig(**values)


def _compute_token_aux_loss(router, logits, padding_mask=None):
    routing_map, scores = compute_routing_scores_for_aux_loss(
        logits,
        router.topk,
        router.score_function,
        padding_mask,
    )
    tokens_per_expert = routing_map.sum(dim=0)
    if router.sp_group is not None and dist.get_world_size(router.sp_group) > 1:
        dist.all_reduce(tokens_per_expert, group=router.sp_group)
    total_num_tokens = tokens_per_expert.sum() / router.topk
    return router._token_aux_loss(scores, tokens_per_expert, total_num_tokens)


def test_token_aux_loss_matches_switch_formula():
    logits = torch.tensor(
        [[2.0, 0.0, -1.0], [0.0, 1.0, 2.0], [1.0, 3.0, 0.0]],
        requires_grad=True,
    )
    scores = torch.softmax(logits, dim=-1)
    top_indices = torch.topk(scores, 2, dim=-1).indices
    routing_map = torch.zeros_like(scores).scatter_(1, top_indices, 1)
    expected = (
        (scores.sum(dim=0) * routing_map.sum(dim=0)).sum()
        * scores.shape[-1]
        / (scores.shape[0] ** 2 * 2)
    )

    router = TopKRouter(
        _router_config(
            num_moe_experts=3,
            moe_router_topk=2,
            moe_router_score_function="softmax",
        )
    )
    actual = _compute_token_aux_loss(router, logits)

    torch.testing.assert_close(actual, expected)


def test_router_aux_uses_raw_logits_not_dispatch_map():
    tracker = MetricTracker()
    router = TopKRouter(
        _router_config(
            hidden_size=4,
            moe_router_topk=1,
            moe_router_score_function="sigmoid",
            moe_router_num_groups=2,
            moe_router_group_topk=1,
            moe_router_enable_expert_bias=True,
        )
    )
    router.expert_bias.copy_(torch.tensor([-10.0, 0.0, 0.0, 10.0]))
    logits = torch.tensor([[[4.0, 3.0, 2.0, 1.0]], [[3.0, 2.0, 1.0, 0.0]]])

    dispatch_map = router.routing(logits)[1]

    raw_scores = torch.sigmoid(logits.reshape(-1, 4))
    raw_scores = raw_scores / raw_scores.sum(dim=-1, keepdim=True)
    raw_top1 = torch.topk(raw_scores, 1, dim=-1).indices
    raw_map = torch.zeros_like(raw_scores).scatter_(1, raw_top1, 1)
    expected = _compute_token_aux_loss(router, logits)
    tracker.collect(router)
    logs = {}
    tracker.report(logs, lambda value: value.reshape(1))

    assert not torch.equal(dispatch_map, raw_map)
    torch.testing.assert_close(torch.tensor(logs["aux_loss"]), expected)


def test_router_aux_does_not_change_forward_routing():
    aux_router = TopKRouter(_router_config())
    plain_router = TopKRouter(
        _router_config(
            moe_aux_loss_coeff=0.0,
        )
    )
    weight = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    aux_router.weight.data.copy_(weight)
    plain_router.weight.data.copy_(weight)
    hidden_states = torch.randn(2, 3, 3)

    aux_probs, aux_routing_map, _, _ = aux_router(hidden_states)
    plain_probs, plain_routing_map, _, _ = plain_router(hidden_states)

    torch.testing.assert_close(aux_probs, plain_probs)
    torch.testing.assert_close(aux_routing_map, plain_routing_map)


def test_aux_loss_autoscaler_adds_scaled_gradient():
    logits = torch.randn(5, 4, requires_grad=True)
    main_loss = logits.square().mean()
    router = TopKRouter(_router_config())
    aux_loss = _compute_token_aux_loss(router, logits) * 0.1
    expected_grad = torch.autograd.grad(
        main_loss + aux_loss * 0.25, logits, retain_graph=True
    )[0]

    MoEAuxLossAutoScaler.set_loss_scale(0.25)
    attached = MoEAuxLossAutoScaler.apply(main_loss, aux_loss)
    # A later microbatch must not overwrite this graph's gradient scale.
    MoEAuxLossAutoScaler.set_loss_scale(1.0)
    attached.backward()

    torch.testing.assert_close(attached, main_loss)
    torch.testing.assert_close(logits.grad, expected_grad)


def test_token_aux_loss_ignores_padding_tokens():
    logits = torch.tensor(
        [
            [2.0, 0.0, -1.0, 0.5],
            [8.0, -4.0, -3.0, -2.0],
            [0.0, 1.0, 2.0, -0.5],
            [-5.0, 7.0, -6.0, -4.0],
        ],
        requires_grad=True,
    )
    padding_mask = torch.tensor([False, True, False, True])
    router = TopKRouter(_router_config(hidden_size=4))

    loss = _compute_token_aux_loss(router, logits, padding_mask)
    loss.backward()

    reference_logits = logits.detach()[~padding_mask].requires_grad_()
    reference_loss = _compute_token_aux_loss(router, reference_logits)
    reference_loss.backward()

    torch.testing.assert_close(loss, reference_loss)
    torch.testing.assert_close(logits.grad[~padding_mask], reference_logits.grad)
    torch.testing.assert_close(
        logits.grad[padding_mask], torch.zeros_like(logits.grad[padding_mask])
    )


def test_token_aux_loss_is_zero_when_every_token_is_padding():
    router = TopKRouter(_router_config(hidden_size=4))
    torch.nn.init.normal_(router.weight)
    hidden_states = torch.randn(3, 1, 4)

    probs, _, _, _ = router(hidden_states, padding_mask=torch.ones(1, 3, dtype=torch.bool))
    probs.sum().backward()

    assert router._metrics["aux_loss"] == 0
    assert torch.isfinite(router.weight.grad).all()


def test_aux_loss_tracker_averages_layers(caplog):
    tracker = MetricTracker()
    model = torch.nn.ModuleList([TopKRouter(_router_config()) for _ in range(2)])
    model[0](torch.randn(2, 3, 3))
    model[1](torch.randn(2, 3, 3))

    layer_expected = [router._metrics["aux_loss"] for router in model]
    expected = sum(layer_expected) / len(model)
    with caplog.at_level(logging.INFO, logger="torchturbo"):
        tracker.collect(model)
    logs = {}
    tracker.report(logs, lambda value: value.reshape(1))

    torch.testing.assert_close(torch.tensor(logs["aux_loss"]), expected)
    torch.testing.assert_close(torch.tensor(logs["aux_loss_scaled"]), expected * 0.1)
    assert {"aux_loss", "aux_loss_scaled"} <= set(logs)


@pytest.mark.parametrize("log_level", [logging.INFO, logging.DEBUG])
def test_aux_loss_tracker_aggregates_backbone_and_mtp_at_all_log_levels(caplog, log_level):
    class MetricModule(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.metrics = {"aux_loss": torch.tensor(value)}

        def pop_metrics(self):
            metrics, self.metrics = self.metrics, {}
            return metrics

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([MetricModule(6.0)])
    model.mtp = torch.nn.Module()
    model.mtp.layers = torch.nn.ModuleList([MetricModule(2.0)])
    tracker = MetricTracker()

    with caplog.at_level(log_level, logger="torchturbo"):
        tracker.collect(model)
        tracker.collect(model)
    assert tracker.counts == {"aux_loss": 2}
    logs = {}
    tracker.report(logs, lambda value: value.reshape(1))

    assert logs == {"aux_loss": 4.0}
    assert tracker.counts == {"aux_loss": 0}


def test_aux_loss_logging_averages_microbatches():
    tracker = MetricTracker()
    for _ in range(4):
        tracker.record(
            {
                "aux_loss": torch.tensor(2.0),
                "aux_loss_scaled": torch.tensor(0.002),
            }
        )

    logs = {}
    tracker.report(logs, lambda value: value.reshape(1))

    assert logs == {"aux_loss": 2.0, "aux_loss_scaled": 0.002}
    assert tracker.counts == {"aux_loss": 0, "aux_loss_scaled": 0}


def _run_sp_aux_loss_test(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        hidden_states = torch.tensor(
            [
                [1.0, 0.5, -0.25],
                [-0.5, 2.0, 0.75],
                [0.25, -1.0, 1.25],
                [1.5, 0.75, -0.5],
                [-1.25, 0.5, 2.0],
            ]
        )
        initial_weight = torch.tensor(
            [
                [0.2, -0.1, 0.3, 0.6],
                [-0.4, 0.5, 0.1, -0.2],
                [0.7, -0.3, 0.4, 0.1],
            ]
        )
        local_hidden_states = hidden_states.chunk(world_size)[rank]

        for score_function, topk in (
            ("softmax", 1),
            ("sigmoid", 2),
            ("sqrtsoftplus", 2),
        ):
            router = TopKRouter(
                _router_config(
                    hidden_size=3,
                    moe_router_topk=topk,
                    moe_router_score_function=score_function,
                ),
                sp_group=dist.group.WORLD,
            )
            weight = initial_weight.clone().requires_grad_()
            loss = _compute_token_aux_loss(router, local_hidden_states @ weight)
            loss.backward()
            dist.all_reduce(weight.grad, op=dist.ReduceOp.SUM)
            weight.grad.div_(world_size)

            reported_loss = loss.detach().clone()
            dist.all_reduce(reported_loss, op=dist.ReduceOp.SUM)
            reported_loss.div_(world_size)

            reference_router = TopKRouter(
                _router_config(
                    hidden_size=3,
                    moe_router_topk=topk,
                    moe_router_score_function=score_function,
                )
            )
            reference_weight = initial_weight.clone().requires_grad_()
            reference_loss = _compute_token_aux_loss(
                reference_router, hidden_states @ reference_weight
            )
            reference_loss.backward()

            torch.testing.assert_close(reported_loss, reference_loss)
            torch.testing.assert_close(weight.grad, reference_weight.grad)

        padding_mask = torch.tensor([False, True, False, False, True])
        local_padding_mask = padding_mask.chunk(world_size)[rank]
        router = TopKRouter(
            _router_config(hidden_size=3),
            sp_group=dist.group.WORLD,
        )
        weight = initial_weight.clone().requires_grad_()
        loss = _compute_token_aux_loss(
            router,
            local_hidden_states @ weight,
            local_padding_mask,
        )
        loss.backward()
        dist.all_reduce(weight.grad, op=dist.ReduceOp.SUM)
        weight.grad.div_(world_size)

        reported_loss = loss.detach().clone()
        dist.all_reduce(reported_loss, op=dist.ReduceOp.SUM)
        reported_loss.div_(world_size)

        reference_router = TopKRouter(_router_config(hidden_size=3))
        reference_weight = initial_weight.clone().requires_grad_()
        reference_loss = _compute_token_aux_loss(
            reference_router,
            hidden_states @ reference_weight,
            padding_mask,
        )
        reference_loss.backward()

        torch.testing.assert_close(reported_loss, reference_loss)
        torch.testing.assert_close(weight.grad, reference_weight.grad)

        reference_router = TopKRouter(_router_config(hidden_size=3))
        reference_weight = initial_weight.T.clone().requires_grad_()
        reference_aux = _compute_token_aux_loss(
            reference_router, hidden_states @ reference_weight.T
        )
        (reference_aux * 0.1).backward()

        for dispatcher in ("alltoall", "flex"):
            router = TopKRouter(
                _router_config(
                    expert_model_parallel_size=world_size, moe_token_dispatcher_type=dispatcher,
                    moe_virtual_expert_load_balance=dispatcher == "flex",
                ),
                sp_group=dist.group.WORLD,
            )
            with torch.no_grad():
                router.weight.copy_(initial_weight.T)
            probs, _, _, _ = router(local_hidden_states.unsqueeze(1))
            (probs * 0.0).sum().backward()
            dist.all_reduce(router.weight.grad)
            torch.testing.assert_close(router.weight.grad / world_size, reference_weight.grad)
    finally:
        dist.destroy_process_group()


def test_sp_aux_loss_matches_unsharded(tmp_path):
    mp.spawn(
        _run_sp_aux_loss_test,
        args=(2, str(tmp_path / "sp_aux_loss")),
        nprocs=2,
        join=True,
    )


def _run_sp_z_loss_test(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        logits = torch.tensor(
            [
                [2.0, 0.0, -1.0, 0.5],
                [8.0, -4.0, -3.0, -2.0],
                [0.0, 1.0, 2.0, -0.5],
                [-5.0, 7.0, -6.0, -4.0],
                [1.5, 0.5, -0.5, 0.0],
                [-2.0, 0.0, 1.0, 0.5],
            ]
        )
        padding_mask = torch.tensor([False, True, False, False, True, True])
        local_logits = logits.chunk(world_size)[rank].clone().requires_grad_()
        local_padding_mask = padding_mask.chunk(world_size)[rank]

        router = TopKRouter(
            _router_config(
                hidden_size=4,
                moe_aux_loss_coeff=0.0,
                moe_z_loss_coeff=0.1,
            ),
            sp_group=dist.group.WORLD,
        )
        attached_logits = router.apply_z_loss(local_logits, local_padding_mask)
        (attached_logits * 0.0).sum().backward()

        averaged_loss = router._metrics["z_loss_scaled"].clone()
        dist.all_reduce(averaged_loss, op=dist.ReduceOp.SUM)
        averaged_loss.div_(world_size)

        reference_logits = logits.clone().requires_grad_()
        reference_loss = z_loss_func(reference_logits, 0.1, padding_mask)
        reference_loss.backward()

        torch.testing.assert_close(averaged_loss, reference_loss)
        torch.testing.assert_close(
            local_logits.grad,
            reference_logits.grad.chunk(world_size)[rank] * world_size,
        )
    finally:
        dist.destroy_process_group()


def test_sp_z_loss_matches_global_valid_token_mean(tmp_path):
    mp.spawn(
        _run_sp_z_loss_test,
        args=(2, str(tmp_path / "sp_z_loss")),
        nprocs=2,
        join=True,
    )


def _run_supervised_tokens_step(rank: int, init_file: str) -> None:
    """Compare DP=2, SP=2, GA=2 against one unsharded supervised-token sum."""
    from torchturbo.engine import EngineConfig, TorchTurboEngine
    from torchturbo.models.base import TurboModel
    from torchturbo.models.modules.moe.moe_layer import MoELayer
    from torchturbo.ops import OpPolicy, get_or_create_ops
    from torchturbo.runtime.cpu import CpuRuntime

    class Model(TurboModel, torch.nn.Module):
        pass

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=4)
    try:
        get_or_create_ops(device_runtime=CpuRuntime(), default_policy=OpPolicy.NATIVE)
        dp_rank, sp_rank = divmod(rank, 2)
        group = [dist.new_group([0, 1]), dist.new_group([2, 3])][dp_rank]
        sp = {"sp_size": 2, "sp_group": group, "sp_rank": sp_rank}
        engine = object.__new__(TorchTurboEngine)
        engine.config = EngineConfig.from_dict({
            "moe": {"z_loss_coeff": 0.1, "z_loss_normalization": "supervised_tokens"},
        })
        engine.backend = SimpleNamespace(get_parallel_context=lambda: {"sp": sp})
        model = Model()
        model.layer = MoELayer(
            _router_config(
                moe_z_loss_coeff=0.1, moe_aux_loss_coeff=0.0, expert_model_parallel_size=2,
                moe_ffn_hidden_size=4, gated_linear_unit=True, activation_func=torch.nn.functional.silu,
            ),
            ep_group=group, sp_group=group,
        )
        torch.manual_seed(317)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=0.2)
        weight = model.layer.router.weight
        hidden = torch.randn(2, 2, 6, 3)
        lengths = torch.tensor([[6, 2], [5, 3]])
        valid = torch.arange(6) < lengths.unsqueeze(-1)
        # DP replica zero has no supervised labels, but all its valid tokens route.
        count = torch.tensor([0, 5])[dp_rank].clone()
        dist.all_reduce(count)
        for step in range(2):
            inputs = {
                "input_ids": torch.arange(6).unsqueeze(0),
                "cu_seq_lens_q": torch.tensor([0, lengths[dp_rank, step]]),
            }
            engine._prepare_moe_runtime(model, inputs, 2, num_items_in_batch=count)
            row = hidden[dp_rank, step]
            runtime = model.layer._runtime_inputs
            probs, _, _, _ = model.layer.router(
                row.chunk(2)[sp_rank].unsqueeze(0),
                padding_mask=runtime.padding_mask,
                accumulate_tokens_per_expert=runtime.accumulate_tokens_per_expert,
            )
            (probs.sum() * 0).backward()
            metrics = model.layer.router.pop_metrics()
            reported = metrics["z_loss"].clone()
            dist.all_reduce(reported, group=group)
            logits = row[valid[dp_rank, step]] @ weight.detach().T
            torch.testing.assert_close(reported / 2, logits.logsumexp(-1).square().mean())
            torch.testing.assert_close(metrics["z_loss_scaled"], metrics["z_loss"] * 0.1)
        dist.all_reduce(weight.grad)
        reference = weight.detach().clone().requires_grad_()
        logits = hidden[valid] @ reference.T
        (0.1 * logits.logsumexp(-1).square().sum() / 5).backward()
        torch.testing.assert_close(weight.grad / 4, reference.grad)
    finally:
        dist.destroy_process_group()


def test_z_loss_uses_supervised_tokens_across_dp_sp_and_accumulation(tmp_path):
    mp.spawn(_run_supervised_tokens_step, args=(str(tmp_path / "supervised_tokens"),), nprocs=4)


def _run_sp_moe_runtime_inputs_test(
    rank: int, world_size: int, init_file: str
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        from torchturbo.models.base import TurboModel

        class Model(TurboModel, torch.nn.Module):
            def forward(self, **kwargs):
                return kwargs

        model = Model()
        cu = torch.tensor([0, 2, 4], dtype=torch.int32)
        inputs = {"input_ids": torch.arange(6).unsqueeze(0), "cu_seq_lens_q": cu}
        parallel_context = {
            "sp": {
                "sp_group": dist.group.WORLD,
                "sp_size": world_size,
                "sp_rank": rank,
            }
        }
        runtime_inputs = model.get_moe_runtime_inputs(inputs, parallel_context)
        expected = torch.tensor([[False, False, False, False, True, True]])

        assert inputs["cu_seq_lens_q"] is cu
        torch.testing.assert_close(
            runtime_inputs.padding_mask, expected.chunk(world_size, dim=1)[rank]
        )

        from torchturbo.engine.backends.fsdp2.backend import FSDP2Backend

        backend = FSDP2Backend.__new__(FSDP2Backend)
        backend.get_sp_info = lambda: parallel_context["sp"]
        model.config = SimpleNamespace(pad_token_id=0)
        cu = torch.tensor([0, 2, 3], dtype=torch.int32)
        packed_inputs = {
            "input_ids": torch.tensor([[1, 2, 3, 70, 70]]),
            "position_ids": torch.tensor([[0, 1, 0, 0, 0]]),
            "cu_seq_lens_q": cu,
            "cu_seq_lens_k": cu,
            "max_length_q": 2,
            "max_length_k": 2,
        }
        prepared = backend.prepare_inputs(model, packed_inputs)
        runtime_inputs = model.get_moe_runtime_inputs(prepared, parallel_context)
        expected = torch.tensor([[False, False, False, True, True, True]])
        torch.testing.assert_close(
            runtime_inputs.padding_mask, expected.chunk(world_size, dim=1)[rank]
        )
        assert prepared["input_ids"].shape == (1, 6)
        assert prepared["cu_seq_lens_q"] is cu
    finally:
        dist.destroy_process_group()


def test_base_moe_runtime_inputs_match_sp_shard(tmp_path):
    mp.spawn(
        _run_sp_moe_runtime_inputs_test,
        args=(2, str(tmp_path / "sp_moe_runtime_inputs")),
        nprocs=2,
        join=True,
    )


def test_base_moe_runtime_inputs_use_packed_boundaries():
    from torchturbo.models.base import TurboModel

    model = TurboModel()
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    inputs = {"input_ids": torch.arange(6).unsqueeze(0), "cu_seq_lens_q": cu}
    parallel_context = {
        "sp": {"sp_group": None, "sp_size": 1, "sp_rank": 0}
    }

    runtime_inputs = model.get_moe_runtime_inputs(inputs, parallel_context)

    assert inputs["cu_seq_lens_q"] is cu
    assert runtime_inputs.padding_mask.tolist() == [[False, False, False, False, True, True]]


def test_packed_tail_does_not_change_router_losses_gradients_or_bias_counts():
    from torchturbo.models.base import TurboModel

    model = TurboModel()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 70, 70]]),
        "cu_seq_lens_q": torch.tensor([0, 2, 3], dtype=torch.int32),
    }
    parallel_context = {
        "sp": {"sp_group": None, "sp_size": 1, "sp_rank": 0}
    }
    runtime_inputs = model.get_moe_runtime_inputs(inputs, parallel_context)
    logits = torch.tensor(
        [[2.0, 0.0, -1.0, 0.5],
         [0.0, 1.0, 2.0, -0.5],
         [1.0, 3.0, 0.0, 0.0],
         [100.0, -100.0, 0.0, 0.0],
         [100.0, -100.0, 0.0, 0.0]],
    ).unsqueeze(0).requires_grad_()
    reference_logits = logits[:, :3].detach().clone().requires_grad_()
    config = _router_config(
        moe_z_loss_coeff=0.1,
        moe_router_enable_expert_bias=True,
    )
    router = TopKRouter(config)
    reference_router = TopKRouter(config)

    scores = router.routing(logits, padding_mask=runtime_inputs.padding_mask)[0]
    reference_scores = reference_router.routing(reference_logits)[0]
    (scores.sum() * 0).backward()
    (reference_scores.sum() * 0).backward()

    torch.testing.assert_close(router.pop_metrics(), reference_router.pop_metrics())
    torch.testing.assert_close(
        router.local_tokens_per_expert, reference_router.local_tokens_per_expert
    )
    torch.testing.assert_close(logits.grad[:, :3], reference_logits.grad)
    torch.testing.assert_close(logits.grad[:, 3:], torch.zeros_like(logits.grad[:, 3:]))


def test_moe_models_inherit_base_runtime_inputs():
    from torchturbo.models.base import TurboModel
    from torchturbo.models.bailing_hybrid.model import TurboBailingMoeV3ForCausalLM
    from torchturbo.models.qwen3_5_moe.model import (
        TurboQwen3_5MoeForConditionalGeneration,
    )

    assert (
        TurboBailingMoeV3ForCausalLM.get_moe_runtime_inputs
        is TurboModel.get_moe_runtime_inputs
    )
    assert (
        TurboQwen3_5MoeForConditionalGeneration.get_moe_runtime_inputs
        is TurboModel.get_moe_runtime_inputs
    )


def _run_sp_group_isolation_test(rank: int, world_size: int, init_file: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        group_index = rank // 2
        group = groups[group_index]
        group_rank = dist.get_rank(group)
        group_logits = (
            torch.tensor(
                [
                    [2.0, 0.0, -1.0, 0.5],
                    [0.0, 1.0, 2.0, -0.5],
                    [1.0, 3.0, 0.0, 0.25],
                    [-1.0, 0.5, 2.5, 1.0],
                    [0.75, -0.25, 1.5, 2.0],
                ]
            )
            + group_index * torch.tensor([0.0, 1.5, -0.5, 0.75])
        )
        local_logits = group_logits.chunk(2)[group_rank].clone().requires_grad_()
        router = TopKRouter(
            _router_config(
                hidden_size=4,
                moe_router_score_function="softmax",
            ),
            sp_group=group,
        )
        loss = _compute_token_aux_loss(router, local_logits)
        loss.backward()

        reported_loss = loss.detach().clone()
        dist.all_reduce(reported_loss, op=dist.ReduceOp.SUM, group=group)
        reported_loss.div_(2)

        reference_router = TopKRouter(
            _router_config(
                hidden_size=4,
                moe_router_score_function="softmax",
            )
        )
        reference_logits = group_logits.clone().requires_grad_()
        reference_loss = _compute_token_aux_loss(reference_router, reference_logits)
        reference_loss.backward()
        reference_local_grad = reference_logits.grad.chunk(2)[group_rank]

        torch.testing.assert_close(reported_loss, reference_loss)
        torch.testing.assert_close(local_logits.grad / 2, reference_local_grad)
    finally:
        dist.destroy_process_group()


def test_sp_aux_loss_is_scoped_to_sp_group(tmp_path):
    mp.spawn(
        _run_sp_group_isolation_test,
        args=(4, str(tmp_path / "sp_aux_loss_groups")),
        nprocs=4,
        join=True,
    )


def test_z_loss_matches_st_moe_formula():
    logits = torch.tensor(
        [[2.0, 0.0, -1.0, 0.5], [0.0, 1.0, 2.0, -0.5], [1.0, 3.0, 0.0, -2.0]]
    )
    expected = torch.mean(torch.square(torch.logsumexp(logits, dim=-1))) * 0.1

    actual = z_loss_func(logits, 0.1)

    torch.testing.assert_close(actual, expected)


def test_z_loss_ignores_padding_tokens():
    logits = torch.tensor(
        [
            [2.0, 0.0, -1.0, 0.5],
            [8.0, -4.0, -3.0, -2.0],
            [0.0, 1.0, 2.0, -0.5],
            [-5.0, 7.0, -6.0, -4.0],
        ],
        requires_grad=True,
    )
    padding_mask = torch.tensor([False, True, False, True])

    loss = z_loss_func(logits, 1.0, padding_mask)
    loss.backward()

    reference_logits = logits.detach()[~padding_mask].requires_grad_()
    reference_loss = z_loss_func(reference_logits, 1.0)
    reference_loss.backward()

    torch.testing.assert_close(loss, reference_loss)
    torch.testing.assert_close(logits.grad[~padding_mask], reference_logits.grad)
    torch.testing.assert_close(
        logits.grad[padding_mask], torch.zeros_like(logits.grad[padding_mask])
    )


def test_router_z_loss_does_not_change_forward_routing():
    z_router = TopKRouter(
        _router_config(
            moe_aux_loss_coeff=0.0,
            moe_z_loss_coeff=0.1,
        )
    )
    plain_router = TopKRouter(
        _router_config(
            moe_aux_loss_coeff=0.0,
            moe_z_loss_coeff=0.0,
        )
    )
    weight = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 10
    z_router.weight.data.copy_(weight)
    plain_router.weight.data.copy_(weight)
    hidden_states = torch.randn(2, 3, 3)

    z_probs, z_routing_map, _, _ = z_router(hidden_states)
    plain_probs, plain_routing_map, _, _ = plain_router(hidden_states)

    torch.testing.assert_close(z_probs, plain_probs)
    torch.testing.assert_close(z_routing_map, plain_routing_map)


def test_z_loss_autoscaler_adds_scaled_gradient(monkeypatch):
    monkeypatch.setattr(MoEAuxLossAutoScaler, "z_loss_token_scale", None)
    logits = torch.randn(5, 4, requires_grad=True)
    main_loss = logits.square().mean()
    z_loss = z_loss_func(logits, 0.1)
    expected_grad = torch.autograd.grad(
        main_loss + z_loss * 0.25, logits, retain_graph=True
    )[0]

    MoEAuxLossAutoScaler.set_loss_scale(0.25)
    attached = MoEAuxLossAutoScaler.apply(main_loss, z_loss)
    attached.backward()

    torch.testing.assert_close(attached, main_loss)
    torch.testing.assert_close(logits.grad, expected_grad)
    MoEAuxLossAutoScaler.set_loss_scale(1.0)


def test_aux_loss_autoscaler_restores_scales_for_recompute(monkeypatch):
    monkeypatch.setattr(MoEAuxLossAutoScaler, "loss_scale", 0.5)
    monkeypatch.setattr(MoEAuxLossAutoScaler, "z_loss_token_scale", 0.25)

    with MoEAuxLossAutoScaler.use_scales(0.125, 0.75):
        assert MoEAuxLossAutoScaler.get_loss_scale() == 0.125
        assert MoEAuxLossAutoScaler.get_z_loss_scale() == 0.75

    assert MoEAuxLossAutoScaler.get_loss_scale() == 0.5
    assert MoEAuxLossAutoScaler.get_z_loss_scale() == 0.25


def test_z_loss_disabled_when_coeff_zero():
    router = TopKRouter(
        _router_config(
            moe_aux_loss_coeff=0.0,
            moe_z_loss_coeff=0.0,
        )
    )
    logits = torch.randn(2, 4, requires_grad=True)

    out = router.apply_z_loss(logits)

    assert out is logits
    assert router.pop_metrics() == {}


def test_supervised_tokens_only_rescale_z_gradient(monkeypatch):
    monkeypatch.setattr(MoEAuxLossAutoScaler, "loss_scale", 0.5)
    monkeypatch.setattr(MoEAuxLossAutoScaler, "z_loss_token_scale", None)
    router = TopKRouter(_router_config(moe_z_loss_coeff=0.1, moe_aux_loss_coeff=0.2))
    logits = torch.randn(1, 4, 4, requires_grad=True)
    default = router.routing(logits)[0]
    metrics = router.pop_metrics()
    MoEAuxLossAutoScaler.set_z_loss_scale(1.0 / 4)
    scaled = router.routing(logits)[0]
    torch.testing.assert_close(default, scaled)
    torch.testing.assert_close(metrics, router.pop_metrics())
    # The supervised denominator replaces the 1/GA scale for z-loss only.
    expected = default.square().sum() + z_loss_func(logits.reshape(-1, 4), 0.1) * 0.5
    torch.testing.assert_close(
        torch.autograd.grad(scaled.square().sum(), logits)[0],
        torch.autograd.grad(expected, logits)[0],
    )


def test_z_loss_tracker_reports_both_losses():
    tracker = MetricTracker()
    router = TopKRouter(
        _router_config(
            moe_aux_loss_coeff=0.1,
            moe_z_loss_coeff=0.01,
        )
    )
    logits = torch.randn(2, 1, 4)

    router.routing(logits)

    expected_z_loss = torch.mean(
        torch.square(torch.logsumexp(logits.reshape(-1, 4), dim=-1))
    )
    tracker.collect(router)
    logs = {}
    tracker.report(logs, lambda value: value.reshape(1))

    assert {
        "aux_loss",
        "aux_loss_scaled",
        "z_loss",
        "z_loss_scaled",
    } <= set(logs)
    torch.testing.assert_close(torch.tensor(logs["z_loss"]), expected_z_loss)
    torch.testing.assert_close(
        torch.tensor(logs["z_loss_scaled"]), expected_z_loss * 0.01
    )
