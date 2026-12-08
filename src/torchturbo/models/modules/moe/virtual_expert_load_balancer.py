# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Adapted from Megatron-LM, megatron/core/transformer/moe/virtual_expert_load_balancer.py.
# Modified by the TorchTurbo contributors.

"""Virtual-expert load balancing, virtual-expert planning, and runtime weight movement.
The load-balancing algorithm implemented here is taken from MoonEP
(https://github.com/moonshotAI/moonep): perfectly balanced expert parallelism through
redundant experts planned online from the router output.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from types import MethodType
from typing import Literal, NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor

from torchturbo.ops import ops
from torchturbo.ops.moe import VirtualExpertPlannerWorkspace
from torchturbo.runtime import get_device_runtime

from .experts import GroupedMLP
from .moe_config import MoEConfig


class WeightDirection(Enum):
    """Weight orientation used when materializing the owner banks for a push."""

    FORWARD = "forward"
    BACKWARD = "backward"


# ---- Planning --------------------------------------------------------------------------------


@dataclass(slots=True)
class VirtualExpertPlan:
    """One forward's routes and in-flight state, retained until its backward finishes.

    ``virtual_experts`` holds [tokens, topk] runtime ids. ``experts_to_copy`` holds
    [EP, local_experts] semantic ids (-1 for unused slots). Each layer-output hook
    retains its own plan. ``ready`` joins the planner stream.
    """

    virtual_experts: torch.Tensor
    experts_to_copy: torch.Tensor
    # The plan's weight push was started and not yet waited for (one wait per push).
    push_in_flight: bool = False
    # The FC layers whose reduction was launched in the backward.
    started: set[int] = field(default_factory=set)
    ready: object | None = None


def plan_virtual_expert_routes(
    top_indices: torch.Tensor, workspace: VirtualExpertPlannerWorkspace, alignment: int = 1,
) -> VirtualExpertPlan:
    """Plan deterministic virtual-expert placement for one EP group and map this rank's routes."""
    if top_indices.dim() != 2 or top_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Virtual-expert planner takes int32/int64 [num_tokens, topk] expert ids.")
    assert alignment == 1, "Virtual experts currently require alignment == 1."
    return VirtualExpertPlan(
        *ops.plan_virtual_expert_routes(top_indices.contiguous(), workspace=workspace)
    )


# ---- Virtual-expert slots --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _VirtualExpertConfig:
    """The expert storage layout used to share slots between compatible layers."""

    group_name: str
    device: torch.device
    ep_size: int
    num_local_experts: int
    member_shapes: tuple[torch.Size, torch.Size]
    dtype: torch.dtype
    grad_dtype: torch.dtype


class _VirtualExpertStorage:
    """Transport arenas and slots shared by layers with the same expert storage layout."""

    def __init__(self, group, config: _VirtualExpertConfig) -> None:
        self.config = config
        self.weight_arena = self.grad_arena = self.weight_handle = self.grad_handle = None
        self.slot_weights = ()
        try:
            self._allocate(group, config)
        except Exception:
            self.destroy()
            raise

    def _allocate(self, group, config: _VirtualExpertConfig) -> None:
        runtime = get_device_runtime()
        device, count = config.device, config.num_local_experts
        self.num_local_experts = count
        self._sections = tuple(count * shape.numel() for shape in config.member_shapes)
        self.weight_arena, self.weight_handle = runtime.allocate_communication_buffer(
            sum(self._sections), dtype=config.dtype, device=device, group=group,
            peer_access=True,
        )
        self.grad_arena, self.grad_handle = runtime.allocate_communication_buffer(
            sum(self._sections), dtype=config.grad_dtype, device=device, group=group,
            peer_access=True,
        )
        self.weight_arena.zero_()
        self.grad_arena.zero_()
        self.slot_weights = tuple(self._slot_parameters(i) for i in range(len(config.member_shapes)))

    @staticmethod
    def _runtime_parameter(weight: torch.Tensor, wgrad: torch.Tensor) -> torch.nn.Parameter:
        parameter = torch.nn.Parameter(weight)
        parameter.wgrad = wgrad
        return parameter

    def slot_weight_view(self, fc_layer: int) -> torch.Tensor:
        """View one FC's contiguous replica slots as a grouped-matmul operand."""
        section = self.weight_arena.split(self._sections)[fc_layer]
        return section.view(self.num_local_experts, *self.config.member_shapes[fc_layer])

    def _slot_parameters(self, fc_layer: int) -> tuple[torch.nn.Parameter, ...]:
        """Pair each replica weight with its gradient view in the same FC and slot."""
        weights = self.slot_weight_view(fc_layer)
        grads = self.grad_arena.split(self._sections)[fc_layer].view_as(weights)
        return tuple(self._runtime_parameter(w, g) for w, g in zip(weights, grads))

    def destroy(self) -> None:
        """Release the windows before destroying their process group."""
        if self.weight_arena is None and self.grad_arena is None:
            return
        get_device_runtime().synchronize()
        with torch.no_grad():
            for slots in self.slot_weights:
                for slot in slots:
                    slot.wgrad = None
                    slot.set_()
        self.slot_weights = ()
        self.weight_handle = self.grad_handle = self.weight_arena = self.grad_arena = None


class _PointerTable(NamedTuple):
    """Device addresses for a kernel and their host snapshot for stability checks."""

    tensor: torch.Tensor
    pointers: list[list[int]]
    row_views: tuple[torch.Tensor, ...]


class _FSDPExpertInputGradients(torch.autograd.Function):
    """Return owner weight gradients before the FSDP expert's post-backward hook."""

    @staticmethod
    def forward(ctx, load_balancer, weight1, weight2, hidden, probs):
        ctx.load_balancer = load_balancer
        ctx.set_materialize_grads(False)
        return hidden, probs

    @staticmethod
    def backward(ctx, hidden_grad, probs_grad):
        balancer = ctx.load_balancer
        balancer._start_pending_grad_reduces()
        return None, *balancer._finish_grad_reduce(), hidden_grad, probs_grad


class _FSDPWeightBridge:
    """Bind current FSDP2 weights and return complete EP gradients before EDP reduction."""

    _experts: GroupedMLP | None = None

    @staticmethod
    def weight_dtype(experts: GroupedMLP) -> torch.dtype:
        """Size the slots for the gathered weights before the first push."""
        state = fully_shard.state(experts)
        if state is not None and state._mp_policy.param_dtype is not None:
            return state._mp_policy.param_dtype
        return experts.fc1_linear.weight.dtype

    @property
    def parameters(self) -> tuple[tuple[torch.nn.Parameter], tuple[torch.nn.Parameter]]:
        """Return the registered owners grouped by FC, including plain parameter replacements."""
        experts = self._experts
        if experts is not None and not isinstance(experts, FSDPModule):
            self._parameters = (experts.fc1_linear.weight,), (experts.fc2_linear.weight,)
        return self._parameters

    @property
    def source_parameters(self) -> tuple[torch.nn.Parameter, torch.nn.Parameter]:
        (fc1,), (fc2,) = self.parameters
        return fc1, fc2

    def _peek_fsdp_weights(self, fc_layer: int, direction: WeightDirection) -> tuple[torch.Tensor, ...]:
        """Return this FC's gathered weights for the push, in local expert order."""
        experts = self._experts
        if fc_layer == 0:
            # Both projections belong to the same FSDP module.
            experts.unshard()
        linear = (experts.fc1_linear, experts.fc2_linear)[fc_layer]
        native, = self.native_weights[fc_layer]
        native.data = self._native_weight(fc_layer, linear.weight)
        native.requires_grad_(linear.weight.requires_grad)
        sources = native.data.unbind()
        table = self._tables[fc_layer].get(direction)
        if table is not None and table.pointers != self._ptrs(sources):
            del self._tables[fc_layer][direction]
        return sources

    def _native_weight(self, fc_layer: int, parameter: torch.Tensor) -> torch.Tensor:
        bank = parameter.detach().unflatten(0, (self.config.num_local_experts, -1))
        slots = self.storage.slot_weights[fc_layer]
        slot = slots[0]
        if bank.shape != (len(slots), *slot.shape) or bank.device != slot.device or bank.dtype != slot.dtype:
            raise ValueError("Weight push requires owner and slot banks of the same shape, device and dtype.")
        return bank if bank[0].is_contiguous() else bank.contiguous()

    def _on_grouped_wgrad_ready(self, fc_layer: int, wgrad: torch.Tensor) -> None:
        """Bind the grouped GEMM's owner and replica rows and start FC2's reduction."""
        count = self.storage.num_local_experts
        slot = self.storage.slot_weights[fc_layer][0].wgrad
        if not (
            wgrad.shape[1:] == slot.shape and count <= wgrad.shape[0] <= 2 * count
            and wgrad.device == slot.device and wgrad.dtype == slot.dtype
        ):
            raise ValueError("Expected all owner wgrads and the active replica prefix with the FC gradient shape, device and dtype.")
        self.native_grads[fc_layer] = wgrad[:count]
        self.replica_grads[fc_layer] = wgrad[count:]
        self._tables[fc_layer].pop("grad", None)
        if fc_layer == 1 and self._start_grad_reduce is not None:
            start = self._start_grad_reduce
            if isinstance(start, weakref.WeakMethod):
                start = start()
            start(fc_layer)

    def wrap_outer_grad_hook(
        self, hidden_states: torch.Tensor, method: Callable, *weights: torch.Tensor,
    ) -> torch.Tensor:
        """Sharded experts hand off gradients inside their own distributed boundary."""
        if isinstance(self._experts, FSDPModule):
            return hidden_states
        return _VirtualExpertHook.apply(hidden_states, method, (), *weights)

    def wrap_expert_inputs(
        self, balancer: VirtualExpertLoadBalancer, hidden: torch.Tensor, probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        experts = self._experts
        if isinstance(experts, FSDPModule):
            return _FSDPExpertInputGradients.apply(balancer, experts.fc1_linear.weight, experts.fc2_linear.weight, hidden, probs)
        return hidden, probs


class _VirtualExperts(_FSDPWeightBridge):
    """One layer's runtime weights and ordinary wgrads over shared virtual slots."""

    def __init__(self, storage: _VirtualExpertStorage, parameters, start_grad_reduce=None) -> None:
        self.storage = storage
        self.config = storage.config
        self._parameters = parameters
        self._start_grad_reduce = (
            weakref.WeakMethod(start_grad_reduce)
            if isinstance(start_grad_reduce, MethodType) else start_grad_reduce
        )
        self.native_grads = [None] * len(parameters)
        self.replica_grads = [None] * len(parameters)
        self.native_weights = []
        self.runtime_weights = []
        for fc_layer, weights in enumerate(parameters):
            slots = storage.slot_weights[fc_layer]
            parameter, = weights
            # FSDP provides full storage at the first push. Plain weights can bind now.
            if isinstance(parameter, DTensor):
                data = slots[0].new_empty(0)
            else:
                data = self._native_weight(fc_layer, parameter)
            native = torch.nn.Parameter(data, requires_grad=parameter.requires_grad)
            self.native_weights.append((native,))
            self.runtime_weights.append((native, *slots))
        self._tables: list[dict[WeightDirection | Literal["grad"], _PointerTable]] = [{} for _ in parameters]

    @staticmethod
    def _ptrs(sources: Sequence[torch.Tensor]) -> list[list[int]]:
        """Unquantized experts have a single data row for every table."""
        return [[source.data_ptr() for source in sources]]

    def get_weight_table(
        self, fc_layer: int, key: WeightDirection | Literal["grad"], sources: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Create the table once per binding and check the actual expert addresses."""
        rows = self._ptrs(sources)
        table = self._tables[fc_layer].get(key)
        native, = self.native_weights[fc_layer]
        if (table is not None and rows != table.pointers) or (
            key != "grad" and self._ptrs(native.unbind()) != rows
        ):
            raise RuntimeError(f"FC{fc_layer + 1} {key}: source or runtime storage moved after binding.")
        if table is None:
            tensor = torch.tensor(rows, dtype=torch.int64, device=self.config.device)
            table = _PointerTable(tensor, rows, tuple(tensor.unbind()))
            self._tables[fc_layer][key] = table
        return table.tensor

    def grad_table(self, fc_layer: int) -> torch.Tensor:
        """Get this FC's owner addresses after its wgrad is bound."""
        if "grad" not in self._tables[fc_layer]:
            owner = self.native_grads[fc_layer]
            if owner is None:
                raise RuntimeError(f"FC{fc_layer + 1} has no bound wgrad.")
            self.get_weight_table(fc_layer, "grad", owner.unbind())
        return self._tables[fc_layer]["grad"].row_views[0]

    def weight_tables(self, direction: WeightDirection) -> tuple[torch.Tensor, ...]:
        """Publish one source table per FC for this push."""
        tables = []
        for fc_layer, _ in enumerate(self.parameters):
            if isinstance(self._experts, FSDPModule):
                sources = self._peek_fsdp_weights(fc_layer, direction)
            else:
                raise RuntimeError("MoonEP requires FSDP2-wrapped experts.")
            tables.append(self.get_weight_table(fc_layer, direction, sources))
        return tuple(tables)

    def prepare_backward(self) -> None:
        return

    def hand_off_wgrads(self, fc_layer: int) -> tuple[torch.Tensor | None]:
        grad = self.native_grads[fc_layer]
        self.native_grads[fc_layer] = self.replica_grads[fc_layer] = None
        self._tables[fc_layer].pop("grad", None)
        return (None if grad is None else grad.flatten(0, 1),)


# ---- Load balancer ---------------------------------------------------------------------------


class _VirtualExpertHook(torch.autograd.Function):
    """Call a method during backward, preserving the tensor gradient.

    Its return values are gradients for ``inputs``. Hold the method weakly: the manager
    retains forward tensors, so a strong reference would keep the autograd graph alive."""

    @staticmethod
    def forward(ctx, tensor, method, args, *inputs):
        """Save the callback for backward and return the tensor unchanged."""
        ctx.method, ctx.args = weakref.WeakMethod(method), args
        return tensor

    @staticmethod
    def backward(ctx, grad):
        """Run the callback to obtain input gradients and preserve the tensor gradient."""
        return (grad, None, None, *(ctx.method()(*ctx.args) or ()))


class VirtualExpertLoadBalancer:
    """Balance HybridEP routes with virtual experts using the MoonEP algorithm.

    With equal token counts, every rank receives tokens * topk routes. Each rank copies
    experts from one owner into num_local_experts slots and reduces their gradients back
    during backward. HybridEP owns token transport; this mixin schedules planning, weight
    movement, and gradient reduction."""

    # Shared by every layer of the process, allocated by the first layer to bind. Two candidate
    # weight streams let the push use a stream distinct from the caller's.
    planner: VirtualExpertPlannerWorkspace | None = None
    planner_stream: object | None = None
    storages: dict[_VirtualExpertConfig, _VirtualExpertStorage] = {}
    weight_streams: tuple[object, object] | None = None
    grad_stream: object | None = None

    def initialize_virtual_expert_load_balancer(
        self,
        *,
        group: torch.distributed.ProcessGroup,
        num_local_experts: int,
        router_topk: int,
        num_experts: int,
        config: MoEConfig,
    ) -> None:
        """Initialize virtual-expert state without initializing the transport parent."""
        self.ep_size = torch.distributed.get_world_size(group=group)
        # Config bounds are validated at construction; check the actual topology before allocation.
        if not (
            self.ep_size == config.expert_model_parallel_size
            and num_experts == config.num_moe_experts
            and num_experts == self.ep_size * num_local_experts
            and router_topk == config.moe_router_topk
        ):
            raise ValueError(
                "Virtual-expert runtime layout must match MoEConfig; got "
                f"EP={self.ep_size}, experts={num_experts}, local={num_local_experts}, "
                f"topk={router_topk}."
            )
        self.group = group
        self.config = config
        self.router_topk = router_topk
        self.num_owned_experts = num_local_experts
        # The planner represents no padding as 1.
        self._alignment = 1
        self._experts_ref: weakref.ReferenceType[GroupedMLP] | None = None
        # The plan of the pass this manager currently owns (see VirtualExpertPlan).
        self._plan: VirtualExpertPlan | None = None
        self._expert_replay_plan: VirtualExpertPlan | None = None
        runtime = get_device_runtime()
        assert runtime.supports_async_streams, "Virtual-expert load balancing requires asynchronous streams."
        # Materialize the events on first record, before training or graph capture.
        self.prefetch_done = runtime.new_event()
        self.grad_reduce_done = runtime.new_event()
        self.planner_done = runtime.new_event()
        for event in (self.prefetch_done, self.grad_reduce_done, self.planner_done):
            event.record(runtime.current_stream())
        # Bound at the first forward, once the expert parameter dtype and device are known.
        self.virtual_experts: _VirtualExperts | None = None

    # ---- binding -----------------------------------------------------------------------------

    def bind_experts(self, experts: torch.nn.Module) -> None:
        """Remember the expert module before FSDP wraps it. Runtime slots bind at first forward."""
        self._experts_ref = weakref.ref(experts)

    def _runtime_init(self, hidden_states: torch.Tensor) -> None:
        """Check the previous pass unwound and bind runtime parameters over the shared slots once."""
        if self._plan is not None:
            raise RuntimeError(
                "Virtual-expert layer input wrapped while the previous pass is still in flight: "
                "its forward was not finalized or its backward did not finish."
            )
        if self.virtual_experts is not None:
            return

        experts = self._experts_ref() if self._experts_ref is not None else None
        if experts is None:
            raise RuntimeError("Virtual-expert load balancer has no bound expert module.")

        for op_name in ("plan_virtual_expert_routes", "virtual_expert_weight_exchange", "virtual_expert_grad_reduce"):
            ops.get_impl(op_name)
        parameters = (experts.fc1_linear.weight,), (experts.fc2_linear.weight,)
        assert all(getattr(p, "main_grad", None) is None for (p,) in parameters), "MoonEP requires ordinary wgrads."
        assert all(w.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64) for (w,) in parameters), (
            "Virtual experts require unquantized weights with alignment == 1."
        )
        dtype = _VirtualExperts.weight_dtype(experts)
        grad_dtype = torch.promote_types(dtype, torch.float32)
        group = dist.group.WORLD if self.group is None else self.group
        config = _VirtualExpertConfig(
            group_name=group.group_name,
            device=hidden_states.device,
            ep_size=self.ep_size,
            num_local_experts=self.num_owned_experts,
            member_shapes=tuple(
                torch.Size((p.shape[0] // self.num_owned_experts, p.shape[1])) for (p,) in parameters
            ),
            dtype=dtype,
            grad_dtype=grad_dtype,
        )
        cls = VirtualExpertLoadBalancer
        if cls.storages:
            bound = next(iter(cls.storages))
            if (bound.group_name, bound.device, bound.ep_size, bound.num_local_experts) != (
                config.group_name,
                config.device,
                config.ep_size,
                config.num_local_experts,
            ):
                raise ValueError(
                    "Virtual-expert layers must share one expert topology. Call "
                    "VirtualExpertLoadBalancer.finalize() before rebuilding process groups."
                )
        storage = cls.storages.get(config)
        runtime = get_device_runtime()
        num_experts = self.ep_size * self.num_owned_experts
        if cls.planner is None or storage is None:
            # Size the SHMEM heap for the planner histogram and slot arenas before allocation.
            arena_numel = self.num_owned_experts * sum(math.prod(shape) for shape in config.member_shapes)
            runtime.shmem.prepare_heap([
                self.ep_size * num_experts * torch.int64.itemsize if cls.planner is None else None,
                arena_numel * config.dtype.itemsize if storage is None else None,
                arena_numel * config.grad_dtype.itemsize if storage is None else None,
            ])
        if cls.planner is None:
            cls.planner = VirtualExpertPlannerWorkspace(
                num_experts=num_experts, device=hidden_states.device, group=group,
                runtime=runtime,
            )
            cls.planner_stream = runtime.new_stream()
            cls.weight_streams = (runtime.new_stream(), runtime.new_stream())
            cls.grad_stream = runtime.new_stream()
        if storage is None:
            storage = _VirtualExpertStorage(group, config)
            cls.storages[config] = storage
        self.virtual_experts = _VirtualExperts(storage, parameters, self._start_grad_reduce)
        self.virtual_experts._experts = weakref.proxy(experts)
        experts.bind_virtual_experts(self)
        experts.fc1_linear.register_forward_pre_hook(
            partial(type(self)._wait_weight_push, weakref.proxy(self))
        )

    @classmethod
    def finalize(cls) -> None:
        """Release shared slots and planner scratch before the expert process group is destroyed.

        Safe to call explicitly or repeatedly.
        """
        if (
            not cls.storages
            and cls.planner is None
            and cls.planner_stream is None
            and cls.weight_streams is None
            and cls.grad_stream is None
        ):
            return
        for storage in cls.storages.values():
            storage.destroy()
        cls.storages.clear()
        if cls.planner is not None:
            cls.planner.destroy()
        cls.planner = cls.planner_stream = cls.weight_streams = cls.grad_stream = None
        # Release unused SHMEM buffers while the process group is still alive.
        get_device_runtime().shmem.release_unused()

    @property
    def num_runtime_experts(self) -> int:
        """Natives plus virtual-expert slots per rank."""
        return 2 * self.num_owned_experts

    def runtime_weights(self, fc_layer: int) -> tuple[torch.Tensor, ...]:
        """Native-then-virtual-expert runtime parameters of one FC layer (0 = FC1, 1 = FC2)."""
        return self.virtual_experts.runtime_weights[fc_layer]

    @property
    def source_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The optimizer-owned FC1 then FC2 parameters."""
        return self.virtual_experts.source_parameters

    @contextmanager
    def _on_side_stream(self, stream, done):
        """Wait on the caller and record completion; a tuple selects a stream distinct from it."""
        runtime = get_device_runtime()
        current = runtime.current_stream()
        if isinstance(stream, tuple):
            stream = next(s for s in stream if s != current)
        stream.wait_stream(current)
        with runtime.stream(stream):
            yield stream
            done.record(stream)

    # ---- forward: dispatcher hooks -----------------------------------------------------------

    def wrap_layer_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Initialize the runtime and finalize gradients at the layer input's backward.

        This follows router/dispatch backward and both FC reductions."""
        self._runtime_init(hidden_states)
        return self.virtual_experts.wrap_outer_grad_hook(
            hidden_states, self._finish_grad_reduce, *self.source_parameters
        )

    # The planner must launch eagerly, so Dynamo breaks the graph around this call.
    @torch.compiler.disable
    @torch.autograd.profiler.record_function("virtual_expert_plan")
    def plan_dispatch(self, top_indices: torch.Tensor) -> None:
        """Overlap planning with independent shared-expert or paired-attention compute."""
        with self._on_side_stream(self.planner_stream, self.planner_done):
            get_device_runtime().record_stream(top_indices, self.planner_stream)
            self._plan = plan_virtual_expert_routes(top_indices, self.planner, self._alignment)
        self._plan.ready = self.planner_done
        self._start_weight_push(WeightDirection.FORWARD)

    def prepare_virtual_expert_dispatch(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attach dispatch-backward work and return what the transport dispatches: the hidden
        states and the ``[num_tokens, topk]`` runtime expert ids (the router's
        probabilities are unchanged by the remap)."""
        hidden_states = self.virtual_experts.wrap_outer_grad_hook(
            hidden_states, self._start_pending_grad_reduces
        )
        if self._plan.ready is not None:
            runtime = get_device_runtime()
            current = runtime.current_stream()
            current.wait_event(self._plan.ready)
            runtime.record_stream(self._plan.virtual_experts, current)
            runtime.record_stream(self._plan.experts_to_copy, current)
        return hidden_states, self._plan.virtual_experts

    def prepare_virtual_expert_combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Attach the backward weight-push wait before transport combine."""
        return _VirtualExpertHook.apply(hidden_states, self._prepare_expert_backward, ())

    def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
        """Close the forward; the layer output's backward hook hands the plan back for its
        backward and starts the backward weight push."""
        plan, self._plan = self._plan, None
        return _VirtualExpertHook.apply(output, self._start_backward, (plan,))

    # ---- weight push -------------------------------------------------------------------------

    @torch.no_grad()
    @torch.autograd.profiler.record_function("virtual_expert_weight_push_start")
    def _start_weight_push(self, direction: WeightDirection) -> None:
        """Push both FCs' weights into the bound virtual slots."""
        if self._plan.push_in_flight:
            raise RuntimeError("Virtual-expert weight prefetch is already outstanding.")
        storage = self.virtual_experts.storage
        plan = self._plan
        runtime = get_device_runtime()
        tables = self.virtual_experts.weight_tables(direction)
        with self._on_side_stream(self.weight_streams, self.prefetch_done) as weight_stream:
            if direction == WeightDirection.FORWARD and plan.ready is not None:
                weight_stream.wait_event(plan.ready)
            runtime.record_stream(plan.experts_to_copy, weight_stream)
            # Recording an address row alone does not retain the storage it points into.
            for (native,) in self.virtual_experts.native_weights:
                runtime.record_stream(native, weight_stream)
            # Saved GEMM inputs keep their version counters. Each backward restores its
            # plan's values through these independent aliases of the same slot storage.
            out = tuple(storage.slot_weight_view(fc_layer).data for fc_layer in range(len(tables)))
            ops.virtual_expert_weight_exchange(
                *(table[0] for table in tables), plan.experts_to_copy,
                ep_group=self.group, out=out, ptr_dtype=storage.config.dtype,
                buffer_handle=storage.weight_handle,
            )
        self._plan.push_in_flight = True

    @torch.no_grad()
    @torch.autograd.profiler.record_function("virtual_expert_weight_push_wait")
    def _wait_weight_push(self, *hook_args) -> None:
        """Make the current stream wait for the pass's push; exactly once per push."""
        plan = self._plan
        if not plan.push_in_flight:
            # Expert-only checkpoint replay follows the wait at combine backward.
            if hook_args and self._expert_replay_plan is plan:
                self._expert_replay_plan = None
                return
            raise RuntimeError("Virtual-expert weights require a started, unwaited prefetch.")
        runtime = get_device_runtime()
        current = runtime.current_stream()
        current.wait_event(self.prefetch_done)
        runtime.record_stream(self.virtual_experts.storage.weight_arena, current)
        plan.push_in_flight = False

    @torch.no_grad()
    def _start_backward(self, plan: VirtualExpertPlan) -> None:
        """At the layer output's backward: take the plan back and start its backward push."""
        if self._plan is not None:
            raise RuntimeError("Virtual-expert backward started while another pass is outstanding.")
        self._plan = plan
        self._start_weight_push(WeightDirection.BACKWARD)

    @contextmanager
    def recompute_context(self) -> Iterator[None]:
        """Isolate a whole-layer checkpoint replay, including non-reentrant early stop."""
        backward_plan, self._plan = self._plan, None
        try:
            yield
        finally:
            if self._plan is not None and self._plan.push_in_flight:
                self._wait_weight_push()
            self.release_routing_state()
            self._plan = backward_plan

    @torch.no_grad()
    def _prepare_expert_backward(self) -> None:
        """Wait for the backward push and prepare accumulating gradients before expert backward."""
        self._wait_weight_push()
        self.virtual_experts.prepare_backward()
        self._expert_replay_plan = self._plan

    # ---- gradient reduction ------------------------------------------------------------------

    @torch.no_grad()
    @torch.autograd.profiler.record_function("virtual_expert_grad_reduce_start")
    def _start_grad_reduce(self, fc_layer: int) -> None:
        """Enqueue the virtual-expert-gradient reduction of one FC layer (0 = FC1, 1 = FC2)
        on the reduction stream, behind everything the compute stream has issued."""
        plan = self._plan
        if plan is None or plan.push_in_flight:
            raise RuntimeError("Virtual-expert gradient reduction needs the prepared backward.")
        if fc_layer in plan.started:
            raise RuntimeError(
                f"Virtual-expert gradient reduction of FC{fc_layer + 1} started twice."
            )
        virtual_experts = self.virtual_experts
        grad_ptrs = virtual_experts.grad_table(fc_layer)
        storage = virtual_experts.storage
        # Both reductions run in order, FC2 first, so the last completion event covers both.
        with self._on_side_stream(self.grad_stream, self.grad_reduce_done) as stream:
            get_device_runtime().record_stream(virtual_experts.native_grads[fc_layer], stream)
            # This reduction only accesses fc_layer's gradients. The other FC may not have
            # reached its wgrad GEMM yet.
            ops.virtual_expert_grad_reduce(
                grad_ptrs, virtual_experts.replica_grads[fc_layer], plan.experts_to_copy,
                ep_group=self.group, grad_buffer=storage.grad_arena,
                arena_offset=0 if fc_layer == 0 else storage._sections[0],
                buffer_handle=storage.grad_handle, ptr_dtype=storage.config.grad_dtype,
            )
        virtual_experts.replica_grads[fc_layer] = None
        plan.started.add(fc_layer)

    def start_fc2_grad_reduce(self) -> None:
        """Start FC2's reduction from the expert backward, right behind FC2's wgrad GEMM."""
        self._start_grad_reduce(1)

    def _start_pending_grad_reduces(self) -> None:
        """Start pending reductions FC2 first. The expert starts FC2 at its wgrad GEMM;
        FC1 starts here after dispatch, overlapping latent/shared-expert/router backward."""
        for fc_layer in (1, 0):
            if fc_layer not in self._plan.started and self.source_parameters[fc_layer].requires_grad:
                self._start_grad_reduce(fc_layer)

    @torch.no_grad()
    @torch.autograd.profiler.record_function("virtual_expert_grad_reduce_wait")
    def _finish_grad_reduce(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Wait for VE reductions and hand off native gradients.

        Finalize FC2 first on the compute stream, returning gradients FC1 first."""
        plan, self._plan = self._plan, None
        self._expert_replay_plan = None
        expected = {i for i, weight in enumerate(self.source_parameters) if weight.requires_grad}
        if plan is None or plan.started != expected:
            raise RuntimeError("Virtual-expert gradient reduction of all trainable FC layers must be started.")
        runtime = get_device_runtime()
        if plan.started:
            runtime.current_stream().wait_event(self.grad_reduce_done)
        plan.started.clear()
        fc2_grads = self.virtual_experts.hand_off_wgrads(1)
        grads = (*self.virtual_experts.hand_off_wgrads(0), *fc2_grads)
        for grad in grads:
            if grad is not None:
                runtime.record_stream(grad, runtime.current_stream())
        return grads
