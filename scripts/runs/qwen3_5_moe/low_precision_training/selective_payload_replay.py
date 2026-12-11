"""Selectively replay checkpointed MoE payloads using existing training operators."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor

from torchturbo.models.modules.comm.comm import all_to_all
from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.ops.providers.npu.moe_permutation import _TokenPermutation
from .fused_grouped_ep import _prepare
from .receiver_grouped_training import ReceiverCombine, ReceiverDispatch, expert_order, exchange, gmm, rank_order
from .receiver_moe_runtime import ReceiverPayloadSchedule
from .retained_dispatch_activation import RetainedDispatch


@dataclass(eq=False)
class PayloadFrame:
    owner: Any
    enabled: bool
    plan: Any = None
    reserved_bytes: int = 0
    slots: dict[str, tuple[list[tuple[torch.Tensor, int, int]], torch.device, tuple[int, ...], torch.dtype]] = field(default_factory=dict)
    buffers: list[torch.Tensor] = field(default_factory=list)
    last_buffer_used: int = 0
    restored: dict[str, torch.Tensor] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    ready: Any = None
    loaded: Any = None


_PINNED_SLAB_BYTES = 256 * 1024 * 1024


class SelectivePayloadCache:
    """Keep native received tensors and exact forward results in reusable pinned storage."""

    def __init__(self, source_token_cap: int) -> None:
        if source_token_cap <= 0:
            raise ValueError("source_token_cap must be positive")
        self.source_token_cap = source_token_cap
        self.frames: list[PayloadFrame] = []
        self.retired: list[PayloadFrame] = []
        self.free_buffers: list[torch.Tensor] = []
        self.streams: dict[torch.device, tuple[Any, Any]] = {}
        self.active = False
        self.reserved_bytes = 0
        self.host_limit = 0
        self.allocated_bytes = 0
        self.counters = dict(recorded=0, replayed=0, prefetched=0, fallback=0,
                             transferred_bytes=0, pooled_allocations=0,
                             peak_pinned_bytes=0, skipped_fc2_forwards=0, reused_fc1_forwards=0, consumer_owned_allocations=0)

    def initialize(self) -> None:
        available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))) * 1024
        world = dist.get_world_size() if dist.is_initialized() else 1
        budget = torch.tensor([available // (2 * world)], device=torch.device("npu", torch.npu.current_device()),
                              dtype=torch.int64)
        if dist.is_initialized():
            dist.all_reduce(budget, op=dist.ReduceOp.MIN)
        self.host_limit = int(budget.item())

    def _streams(self, device: torch.device) -> tuple[Any, Any]:
        if device not in self.streams:
            self.streams[device] = (torch.npu.Stream(device=device), torch.npu.Stream(device=device))
        return self.streams[device]

    def _buffer(self) -> torch.Tensor:
        if self.free_buffers:
            return self.free_buffers.pop()
        if self.allocated_bytes + _PINNED_SLAB_BYTES > self.host_limit:
            raise RuntimeError("Pinned payload budget exceeded its uniform admission bound")
        buffer = torch.empty(_PINNED_SLAB_BYTES, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.allocated_bytes += _PINNED_SLAB_BYTES
        self.counters["pooled_allocations"] += 1
        self.counters["peak_pinned_bytes"] = max(self.counters["peak_pinned_bytes"], self.allocated_bytes)
        return buffer

    def reap(self) -> None:
        remaining = []
        for frame in self.retired:
            if frame.loaded.query():
                self.free_buffers.extend(frame.buffers)
                frame.buffers.clear()
                frame.slots.clear()
            else:
                remaining.append(frame)
        self.retired = remaining

    def begin_record(self, owner: Any, execution: Any, module: torch.nn.Module) -> PayloadFrame:
        self.reap()
        counts = owner.global_expert_splits.reshape(owner.ep_size, owner.ep_size, owner.num_local_experts)
        maximum_received = int(counts.sum(axis=(0, 2)).max())
        hidden = module.config.hidden_size
        fc1_width = module.config.moe_ffn_hidden_size * (2 if module.config.gated_linear_unit else 1)
        topk = module.config.moe_router_topk
        # Every EP peer sees the same count matrix and uses the same admission.
        payload_bytes = 1 if execution.mode == "hif8" else 2
        required = int(1.10 * (maximum_received * (payload_bytes * hidden + 2 * fc1_width + 8)
                       + self.source_token_cap * (2 * hidden + 8 * topk)
                       + 4 * 1048576))
        required = ((required + _PINNED_SLAB_BYTES - 1) // _PINNED_SLAB_BYTES) * _PINNED_SLAB_BYTES
        enabled = self.reserved_bytes + required <= self.host_limit
        frame = PayloadFrame(owner, enabled, execution.plan, required if enabled else 0)
        frame.metadata["mode"] = execution.mode
        self.frames.append(frame)
        if enabled:
            self.reserved_bytes += required
        else:
            self.counters["fallback"] += 1
        return frame

    def capture(self, frame: PayloadFrame, name: str, value: torch.Tensor) -> None:
        if not value.is_contiguous():
            value = value.contiguous()
        flat = value.reshape(-1).view(torch.uint8)
        segments = []
        source_offset = 0
        offload, _ = self._streams(value.device)
        offload.wait_stream(torch.npu.current_stream(value.device))
        with torch.npu.stream(offload):
            while source_offset < flat.numel():
                if not frame.buffers or frame.last_buffer_used == _PINNED_SLAB_BYTES:
                    frame.buffers.append(self._buffer())
                    frame.last_buffer_used = 0
                size = min(flat.numel() - source_offset, _PINNED_SLAB_BYTES - frame.last_buffer_used)
                buffer = frame.buffers[-1]
                host = buffer.narrow(0, frame.last_buffer_used, size)
                host.copy_(flat.narrow(0, source_offset, size), non_blocking=True)
                segments.append((buffer, frame.last_buffer_used, size))
                frame.last_buffer_used += size
                source_offset += size
            value.record_stream(offload)
        frame.slots[name] = (segments, value.device, tuple(value.shape), value.dtype)
        self.counters["transferred_bytes"] += flat.numel()

    def seal(self, frame: PayloadFrame) -> None:
        device = frame.slots["output"][1]
        offload, _ = self._streams(device)
        frame.ready = torch.npu.Event()
        frame.ready.record(offload)
        self.counters["recorded"] += 1

    def prefetch(self, frame: PayloadFrame) -> None:
        if not frame.enabled or frame.loaded is not None:
            return
        device = frame.slots["output"][1]
        current = torch.npu.current_stream(device)
        _, stream = self._streams(device)
        for name, (_, target, shape, dtype) in frame.slots.items():
            frame.restored[name] = torch.empty(shape, dtype=dtype, device=target)
            self.counters["consumer_owned_allocations"] += 1
        stream.wait_stream(current)
        stream.wait_event(frame.ready)
        with torch.npu.stream(stream):
            for name, (segments, target, shape, dtype) in frame.slots.items():
                value = frame.restored[name]
                flat = value.reshape(-1).view(torch.uint8)
                destination_offset = 0
                for buffer, offset, size in segments:
                    flat.narrow(0, destination_offset, size).copy_(
                        buffer.narrow(0, offset, size), non_blocking=True)
                    destination_offset += size
                value.record_stream(stream)
            frame.loaded = torch.npu.Event()
            frame.loaded.record(stream)
        self.counters["prefetched"] += 1

    def begin_replay(self, owner: Any) -> PayloadFrame | None:
        candidates = [frame for frame in self.frames if frame.owner is owner]
        if not candidates:
            return None
        frame = candidates[-1]
        self.frames.remove(frame)
        self.reserved_bytes -= frame.reserved_bytes
        if frame.enabled:
            self.prefetch(frame)
            previous = next((candidate for candidate in reversed(self.frames) if candidate.enabled), None)
            if previous is not None:
                self.prefetch(previous)
        return frame

    def restore(self, frame: PayloadFrame) -> dict[str, torch.Tensor]:
        device = frame.slots["output"][1]
        current = torch.npu.current_stream(device)
        current.wait_event(frame.loaded)
        values = frame.restored
        frame.restored = {}
        for value in values.values():
            value.record_stream(current)
        self.retired.append(frame)
        self.counters["replayed"] += 1
        return values

    @contextmanager
    def scope(self) -> Iterator[None]:
        if self.active:
            raise RuntimeError("Nested payload replay scopes are unsupported")
        self.active = True
        try:
            yield
            if self.frames:
                raise RuntimeError("Checkpoint payload frames were not consumed during backward")
        finally:
            self.active = False
            for offload, prefetch in self.streams.values():
                offload.synchronize()
                prefetch.synchronize()
            for frame in self.frames:
                self.free_buffers.extend(frame.buffers)
                frame.buffers.clear()
            self.frames.clear()
            self.reap()
            self.reserved_bytes = 0

    def close(self) -> None:
        for offload, prefetch in self.streams.values():
            offload.synchronize()
            prefetch.synchronize()
        self.frames.clear()
        self.retired.clear()
        self.free_buffers.clear()
        self.allocated_bytes = self.reserved_bytes = 0


class CaptureReceivedPayload(ReceiverDispatch):
    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, weight: torch.Tensor, plan: Any,
                mode: str, cache: SelectivePayloadCache, frame: PayloadFrame) -> torch.Tensor:
        output = ReceiverDispatch.forward(ctx, inputs, weight, plan, mode, True)
        received, _, xs, _, ends = ctx.to_save
        frame.metadata.update(xs=xs, ends=ends)
        cache.capture(frame, "received", received)
        cache.capture(frame, "fc1", output)
        return output


class ReplayExpertBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, tokens: torch.Tensor, probabilities: torch.Tensor,
                w1: torch.Tensor, w2: torch.Tensor, module: torch.nn.Module,
                cache: SelectivePayloadCache, frame: PayloadFrame, dispatcher: Any) -> torch.Tensor:
        values = cache.restore(frame)
        ctx.save_for_backward(values["received"], frame.metadata["xs"], frame.metadata["ends"],
                              values["probabilities"], values["expert_indices"], w1, w2, values["fc1"])
        ctx.plan = frame.plan
        ctx.mode = frame.metadata["mode"]
        ctx.module = module
        ctx.dispatcher = dispatcher
        ctx.input_dtype = tokens.dtype
        ctx.probability_shape = probabilities.shape
        ctx.probability_dtype = probabilities.dtype
        ctx.cache = cache
        return values["output"]

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        received, xs, ends, probabilities, expert_indices, w1, w2, fc1 = ctx.saved_tensors
        # An expert-only checkpoint has no parent combine call during recompute.
        ctx.dispatcher._selective_payload_bypass = None
        grad_raw, _ = _TokenPermutation.apply(grad_output.reshape(-1, grad_output.shape[-1]).contiguous(),
                                             expert_indices, None)
        pending_quantization = None
        if ctx.mode == "hif8" and ctx.plan.receiver_quantizer.overlap_weight_preparation:
            from .receiver_quantization import PENDING_COUNTERS
            pending_quantization = ctx.plan.receiver_quantizer.begin_quantization(grad_raw, 224.)
            PENDING_COUNTERS["activation_preparation"] += 1
        with torch.profiler.record_function("flow::experts::replay_fc1"):
            wq1, ws1 = _prepare(w1.to(ctx.input_dtype), 15., ctx.mode)
            requantize_w1 = ctx.mode == "hif8" and w1.dtype == ctx.input_dtype
            saved_weight1 = w1 if requantize_w1 else wq1
            del wq1
            ctx.cache.counters["reused_fc1_forwards"] += 1
        with torch.enable_grad():
            fc1_leaf = fc1.detach().requires_grad_(True)
            p_leaf = probabilities.detach().requires_grad_(True)
            activated = ctx.module.activation_func_with_probs(fc1_leaf, p_leaf)
        with torch.profiler.record_function("flow::experts::replay_activation_payload"):
            act_q, act_scale = _prepare(activated.detach(), 15., ctx.mode)
            wq2, ws2 = _prepare(w2.to(ctx.input_dtype), 15., ctx.mode)
            requantize_w2 = ctx.mode == "hif8" and w2.dtype == ctx.input_dtype
            saved_weight2 = w2 if requantize_w2 else wq2
            del wq2
            combine_ctx = SimpleNamespace(
                pending_sender_quantization=pending_quantization,
                plan=ctx.plan, mode=ctx.mode, input_dtype=ctx.input_dtype, weight_dtype=w2.dtype,
                requantize_weight=requantize_w2, saved_tensors=(act_q, saved_weight2, act_scale, ws2, ends))
            del pending_quantization
            grad_act, dw2, *_ = ReceiverCombine.backward(combine_ctx, grad_raw)
            del act_q, grad_raw
        with torch.enable_grad():
            grad_fc1, grad_p = torch.autograd.grad(activated, (fc1_leaf, p_leaf), grad_act)
        del activated, grad_act, fc1, fc1_leaf, p_leaf
        dispatch_ctx = SimpleNamespace(
            plan=ctx.plan, mode=ctx.mode, input_dtype=ctx.input_dtype, weight_dtype=w1.dtype,
            requantize_weight=requantize_w1, saved_tensors=(received, saved_weight1, xs, ws1, ends),
            needs_input_grad=(ctx.needs_input_grad[0], ctx.needs_input_grad[2]),
            working_weight_gradient_bytes=w1.numel() * received.new_empty((), dtype=ctx.input_dtype).element_size())
        dx, dw1, *_ = RetainedDispatch.backward(dispatch_ctx, grad_fc1)
        dp = None
        if ctx.needs_input_grad[1]:
            dp = exchange(rank_order(grad_p, ctx.plan), ctx.plan, reverse=True)
            dp = dp.reshape(ctx.probability_shape).to(ctx.probability_dtype)
        ctx.cache.counters["skipped_fc2_forwards"] += 1
        return dx, dp, dw1, dw2, None, None, None, None


class SelectiveReplayExecution:
    def __init__(self, original: Any, dispatcher: Any, cache: SelectivePayloadCache,
                 combine: Any) -> None:
        self.original = original
        self.dispatcher = dispatcher
        self.cache = cache
        self.combine = combine

    def __call__(self, module: torch.nn.Module, tokens: torch.Tensor,
                 counts: torch.Tensor, probs: torch.Tensor) -> tuple[torch.Tensor, None]:
        if not self.cache.active:
            return self.original(module, tokens, counts, probs)
        execution = self.original.execution
        if torch.is_grad_enabled():
            frame = self.cache.begin_replay(self.dispatcher)
            if frame is None or not frame.enabled:
                return self.original(module, tokens, counts, probs)
            w1 = module.fc1_linear.weight.to_local() if isinstance(module.fc1_linear.weight, DTensor) else module.fc1_linear.weight
            w2 = module.fc2_linear.weight.to_local() if isinstance(module.fc2_linear.weight, DTensor) else module.fc2_linear.weight
            w1 = w1.view(module.num_local_experts, module.config.hidden_size, -1)
            w2 = w2.view(module.num_local_experts, -1, module.config.hidden_size)
            output = ReplayExpertBackward.apply(tokens, probs, w1, w2, module, self.cache, frame, self.dispatcher)
        else:
            frame = self.cache.begin_record(self.dispatcher, execution, module)
            if not frame.enabled:
                return self.original(module, tokens, counts, probs)
            w1 = module.fc1_linear.weight.to_local() if isinstance(module.fc1_linear.weight, DTensor) else module.fc1_linear.weight
            w2 = module.fc2_linear.weight.to_local() if isinstance(module.fc2_linear.weight, DTensor) else module.fc2_linear.weight
            w1 = w1.view(module.num_local_experts, module.config.hidden_size, -1)
            w2 = w2.view(module.num_local_experts, -1, module.config.hidden_size)
            received_probs = all_to_all(execution.plan.group, probs, execution.output_splits, execution.input_splits)
            expert_probs = expert_order(received_probs.unsqueeze(1), execution.plan)
            fc1 = CaptureReceivedPayload.apply(tokens, w1, execution.plan, execution.mode, self.cache, frame)
            intermediate = module.activation_func_with_probs(fc1, expert_probs)
            raw_output = ReceiverCombine.apply(intermediate, w2, execution.plan, execution.mode, False)
            expert_indices = self.dispatcher.permutation_expert_indices
            output = self.combine(raw_output)
            self.cache.capture(frame, "probabilities", expert_probs.clone())
            self.cache.capture(frame, "expert_indices", expert_indices.clone())
            self.cache.capture(frame, "output", output.clone())
            self.cache.seal(frame)
        self.dispatcher._selective_payload_bypass = tuple(output.shape)
        return output, None


class SelectiveReplayFactory:
    def __init__(self, original: Any, cache: SelectivePayloadCache, combine: Any) -> None:
        self.original, self.cache, self.combine = original, cache, combine

    def __call__(self, dispatcher: Any, tokens: torch.Tensor) -> Any:
        execution = self.original(dispatcher, tokens)
        if execution is None or execution.execution.mode not in {"bf16","hif8"}:
            return execution
        execution.execution.plan.receiver_quantizer.overlap_weight_preparation = True
        return SelectiveReplayExecution(execution, dispatcher, self.cache, self.combine)


class SelectivePayloadSchedule(ReceiverPayloadSchedule):
    """Install a checkpoint-only payload schedule without replacing NPU kernels."""

    def __init__(self, source_token_cap: int) -> None:
        super().__init__()
        self.cache = SelectivePayloadCache(source_token_cap)
        self.combines: list[tuple[Any, Any]] = []

    def install(self, model: torch.nn.Module) -> list[dict[str, Any]]:
        groups = super().install(model)
        self.cache.initialize()
        for layer, _, dispatcher, _ in self.originals:
            experts = layer.experts
            if (experts.config.moe_apply_probs_on_input
                    or experts.config.activation_func not in (F.silu, F.gelu)
                    or type(experts).activation_func_with_probs is not GroupedMLP.activation_func_with_probs):
                continue
            original_combine = dispatcher.combine_postprocess

            def combine(this: Any, value: torch.Tensor, original: Any = original_combine) -> torch.Tensor:
                expected = getattr(this, "_selective_payload_bypass", None)
                if expected is None:
                    return original(value)
                this._selective_payload_bypass = None
                if tuple(value.shape) != expected:
                    raise RuntimeError("Unexpected shape at selective MoE combine boundary")
                this.permutation_row_indices = None
                this.permutation_expert_indices = None
                return value

            self.combines.append((dispatcher, original_combine))
            dispatcher.combine_postprocess = MethodType(combine, dispatcher)
            layer.ep_execution_factory = SelectiveReplayFactory(layer.ep_execution_factory, self.cache, original_combine)
        return groups

    def remove(self) -> None:
        for dispatcher, original in self.combines:
            dispatcher.combine_postprocess = original
            dispatcher._selective_payload_bypass = None
        self.combines.clear()
        self.cache.close()
        super().remove()
