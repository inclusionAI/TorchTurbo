"""Contracts for source packing, EP stages, and dispatcher metadata."""

import importlib

import numpy as np
import pytest
import torch
import torch.distributed as dist

from torchturbo.models.modules.moe import token_dispatcher as dispatch_module
from torchturbo.models.modules.moe.moe_config import MoEConfig
from torchturbo.models.modules.moe.moe_layer import MoELayer
from torchturbo.models.modules.moe.utils import maybe_move_tensor_to_cpu
from torchturbo.ops import OpPolicy, get_or_create_ops
from torchturbo.runtime import is_npu_available
from torchturbo.runtime.cpu import CpuRuntime
from torchturbo.runtime.npu import NpuRuntime


def test_moonep_requires_flex_dispatcher():
    with pytest.raises(ValueError, match="requires moe_token_dispatcher='flex'"):
        MoEConfig(
            hidden_size=8, moe_ffn_hidden_size=4, num_moe_experts=4,
            moe_token_dispatcher="alltoall", moe_virtual_expert_load_balance=True,
        )


def test_moonep_requires_multiple_ep_ranks(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    config = MoEConfig(
        hidden_size=8, moe_ffn_hidden_size=4, num_moe_experts=4,
        moe_token_dispatcher="flex", moe_virtual_expert_load_balance=True,
    )
    with pytest.raises(ValueError, match="requires EP >= 2"):
        MoELayer(config, ep_group=None)


@pytest.mark.parametrize("as_numpy", [False, True])
def test_cpu_counts_honor_host_representation(as_numpy):
    counts = torch.tensor([3, 0, 5])
    result = maybe_move_tensor_to_cpu(counts, as_numpy=as_numpy)
    if as_numpy:
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, [3, 0, 5])
    else:
        assert result is counts


@pytest.fixture
def backend():
    return CpuRuntime, OpPolicy.NATIVE


@pytest.fixture(autouse=True)
def dispatch_device(monkeypatch, backend):
    runtime_type, policy = backend
    runtime = runtime_type()
    monkeypatch.setattr(importlib.import_module("torchturbo.ops.ops"), "_OPS", None)
    monkeypatch.setattr(importlib.import_module("torchturbo.runtime.runtime"), "_SELECTED_RUNTIME", runtime)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    get_or_create_ops(device_runtime=runtime, default_policy=policy)
    return runtime.device


requires_npu = pytest.mark.skipif(not is_npu_available(), reason="NPU is unavailable")


@pytest.mark.parametrize("backend", [
    pytest.param((CpuRuntime, OpPolicy.NATIVE), id="cpu"),
    pytest.param((NpuRuntime, OpPolicy.NATIVE), marks=requires_npu, id="npu-native"),
    pytest.param((NpuRuntime, OpPolicy.AUTO), marks=requires_npu, id="npu-auto"),
])
@pytest.mark.parametrize(("topk", "num_tokens"), [(1, 3), (2, 3), (2, 0)], ids=["top1", "top2", "empty"])
@pytest.mark.parametrize(("dispatcher_type", "moe_apply_probs_on_unpermute"), [
    ("alltoall", False),
    ("alltoall", True),
    # Weighted unpermute keeps router weights off the HybridEP transport,
    # which plain (non-MoonEP) flex does not support.
    ("flex", False),
], ids=["alltoall-weight-in-experts", "alltoall-apply-probs-on-unpermute", "flex-weight-in-experts"])
def test_dispatch_preserves_selected_experts_and_router_gradients(
    dispatch_device, dispatcher_type, topk, num_tokens, moe_apply_probs_on_unpermute,
):
    config = MoEConfig(
        num_moe_experts=4, moe_router_topk=topk, moe_token_dispatcher=dispatcher_type,
        moe_apply_probs_on_unpermute=moe_apply_probs_on_unpermute,
    )
    dispatcher_cls = (
        dispatch_module.MoEAlltoAllTokenDispatcher if dispatcher_type == "alltoall"
        else dispatch_module.MoEFlexTokenDispatcher
    )
    dispatcher = dispatcher_cls(4, list(range(4)), config, object())

    tokens = torch.tensor([[1., 9., 2., 9.], [3., 9., 4., 9.], [5., 9., 6., 9.]],
                          device=dispatch_device, dtype=torch.bfloat16)
    x = tokens.repeat(1, 64)[:num_tokens, ::2].requires_grad_()
    probs = torch.tensor([[0., 7., 8., .5], [9., .25, 0., 6.], [.75, 4., .25, 5.]],
                         device=dispatch_device).T.contiguous().T[:num_tokens].requires_grad_()
    ids = torch.tensor([[0, 3], [1, 2], [0, 2]], device=dispatch_device)[:num_tokens, :topk]

    if dispatcher_type == "flex":
        h, p = dispatcher.dispatch_preprocess(x, ids, probs)
    else:
        mask = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, ids, True)
        h, p = dispatcher.dispatch_preprocess(x, mask, probs, expert_indices=ids)
    h, p = dispatcher.token_dispatch(h, p)
    h, counts, p = dispatcher.dispatch_postprocess(h, p)
    torch.testing.assert_close(counts.cpu(), torch.bincount(ids.cpu().flatten(), minlength=4))
    if moe_apply_probs_on_unpermute:
        # Probs never join the transport; experts run unweighted and the
        # weighted unpermute restores the router-weighted combination.
        assert p is None
        expert_output = h.to(x.dtype)
    else:
        expert_output = (h * p[:, None]).to(x.dtype)
    y = dispatcher.token_combine(dispatcher.combine_preprocess(expert_output))
    y = dispatcher.combine_postprocess(y)

    ref_x = x.detach().clone().requires_grad_()
    ref_probs = probs.detach().clone().requires_grad_()
    expected = (ref_x * ref_probs.gather(1, ids).sum(1, keepdim=True)).to(x.dtype)
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad)
    torch.testing.assert_close(probs.grad, ref_probs.grad)



@pytest.mark.parametrize(
    "dispatcher_cls,dispatcher_type",
    [
        (dispatch_module.MoEAlltoAllTokenDispatcher, "alltoall"),
        (dispatch_module.MoEFlexTokenDispatcher, "flex"),
    ],
)
def test_six_stages_restore_token_order_and_gradients(dispatcher_cls, dispatcher_type):
    dispatcher = dispatcher_cls(
        2, [0, 1], MoEConfig(
            num_moe_experts=2,
            moe_router_topk=1,
            moe_token_dispatcher=dispatcher_type,
        ), object(),
    )
    x = torch.tensor([[10.0], [20.0], [30.0]], requires_grad=True)
    probs = torch.tensor([[0.0, 0.5], [0.25, 0.0], [0.0, 0.75]], requires_grad=True)
    packed, packed_probs = dispatcher.dispatch_preprocess(x, probs.detach().bool(), probs)
    if dispatcher_type == "alltoall":
        torch.testing.assert_close(packed, torch.tensor([[20.0], [10.0], [30.0]]))
    received, received_probs = dispatcher.token_dispatch(packed, packed_probs)
    torch.testing.assert_close(received, torch.tensor([[20.0], [10.0], [30.0]]))
    torch.testing.assert_close(received_probs, torch.tensor([.25, .5, .75]))
    local, counts, local_probs = dispatcher.dispatch_postprocess(received, received_probs)
    torch.testing.assert_close(counts, torch.tensor([1, 2]))
    torch.testing.assert_close(local_probs, received_probs)
    local = local * local_probs.unsqueeze(-1)
    returned = dispatcher.token_combine(dispatcher.combine_preprocess(local))
    output = dispatcher.combine_postprocess(returned)
    torch.testing.assert_close(output, torch.tensor([[5.0], [5.0], [22.5]]))
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[0.5], [0.25], [0.75]]))
    torch.testing.assert_close(probs.grad, torch.tensor([[0.0, 10.0], [20.0, 0.0], [0.0, 30.0]]))

    other = torch.tensor([[40.0], [50.0]])
    other_probs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    other_packed, other_packed_probs = dispatcher.dispatch_preprocess(
        other, other_probs.bool(), other_probs,
    )
    other_received, _ = dispatcher.token_dispatch(other_packed, other_packed_probs)
    other_returned = dispatcher.token_combine(dispatcher.combine_preprocess(other_received))
    torch.testing.assert_close(dispatcher.combine_postprocess(other_returned), other)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_combine_sums_already_weighted_expert_outputs(dtype):
    dispatcher = dispatch_module.MoEAlltoAllTokenDispatcher(
        3, [0, 1, 2], MoEConfig(
            num_moe_experts=3, moe_router_topk=2,
        ), object(),
    )
    x = torch.tensor([[10.], [20.], [30.]], dtype=dtype, requires_grad=True)
    probs = torch.tensor([
        [.25, 0., .5], [0., .75, .125], [.125, .25, 0.],
    ], requires_grad=True)
    packed, packed_probs = dispatcher.dispatch_preprocess(
        x, probs.detach().bool(), probs,
        expert_indices=torch.tensor([[0, 2], [1, 2], [0, 1]]),
    )
    packed = (packed * packed_probs.unsqueeze(-1)).to(dtype)
    output = dispatcher.combine_postprocess(packed)
    torch.testing.assert_close(output, torch.tensor([[7.5], [17.5], [11.25]], dtype=dtype))
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[.75], [.875], [.375]], dtype=dtype))
    torch.testing.assert_close(probs.grad, torch.tensor([
        [10., 0., 10.], [0., 20., 20.], [30., 30., 0.],
    ]))


def test_two_rank_counts_and_receiver_expert_order(monkeypatch):
    # Rank 1 owns E2/E3. Rank 0 sends it four rows, and rank 1 sends three.
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        dispatch_module, "gather_from_sequence_parallel_region",
        lambda counts, group: torch.tensor([1, 1, 2, 2, 1, 2, 1, 2]),
    )
    dispatcher = dispatch_module.MoEAlltoAllTokenDispatcher(
        2, [2, 3], MoEConfig(
            num_moe_experts=4,
            moe_router_topk=2,
        ), object(),
    )
    x = torch.tensor([[10.0], [20.0], [30.0]])
    routing_map = torch.tensor([
        [False, True, False, True],
        [True, True, False, False],
        [False, False, True, True],
    ])
    packed, _ = dispatcher.dispatch_preprocess(
        x, routing_map, routing_map.float(),
        expert_indices=torch.tensor([[1, 3], [0, 1], [2, 3]]),
    )
    torch.testing.assert_close(packed.flatten(), torch.tensor([20., 10., 20., 30., 10., 30.]))
    np.testing.assert_array_equal(dispatcher.input_splits, [3, 3])
    np.testing.assert_array_equal(dispatcher.output_splits, [4, 3])
    torch.testing.assert_close(dispatcher.tokens_per_expert, torch.tensor([3, 4]))
    received = torch.tensor([[201.], [202.], [301.], [302.], [203.], [303.], [304.]])
    probs = torch.arange(1., 8.) / 10
    local, _, local_probs = dispatcher.dispatch_postprocess(received, probs)
    torch.testing.assert_close(local.flatten(), torch.tensor([201., 202., 203., 301., 302., 303., 304.]))
    torch.testing.assert_close(local_probs, torch.tensor([.1, .2, .5, .3, .4, .6, .7]))
    torch.testing.assert_close(dispatcher.combine_preprocess(local), received)


@pytest.mark.parametrize("use_ids", [False, True], ids=["boolean_routes", "integer_routes"])
def test_ordinary_flex_uses_expert_column_weights_when_topk_selects_all_experts(use_ids):
    config = MoEConfig(num_moe_experts=2, moe_router_topk=2, moe_token_dispatcher="flex")
    dispatcher = dispatch_module.MoEFlexTokenDispatcher(2, [0, 1], config, object())
    indices = torch.tensor([[1, 0]])
    weights = torch.tensor([[.25, .75]], requires_grad=True)
    routes = indices if use_ids else torch.ones_like(indices, dtype=torch.bool)
    hidden, probs = dispatcher.dispatch_preprocess(torch.ones(1, 1), routes, weights)
    torch.testing.assert_close(probs, weights)
    _, dispatched_probs = dispatcher.token_dispatch(hidden, probs)
    torch.testing.assert_close(dispatched_probs, torch.tensor([.25, .75]))
    dispatched_probs.backward(torch.tensor([2., 5.]))
    torch.testing.assert_close(weights.grad, torch.tensor([[2., 5.]]))


