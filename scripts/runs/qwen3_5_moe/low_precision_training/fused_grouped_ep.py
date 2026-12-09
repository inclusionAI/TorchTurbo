"""Training schedules around existing native AllToAllV/GMM interfaces.

All tensors and gradients keep the framework's public high precision dtypes.
Only transient HiFloat8 payloads and their scales are retained for reuse.
No NPU operator or kernel implementation is defined in this module.
"""
from dataclasses import dataclass
import torch
import torch.distributed as dist
import torch_npu
from torchao_npu.ops.npu import hifloat8_dynamic_quant, hifloat8_static_quant
from torchao_npu.features.training.hifloat8.hifloat8_gmm import _grouped_mm


@dataclass
class ExpertChunk:
    start: int
    stop: int
    send: list[int]
    recv: list[int]
    source_slices: list[tuple[int, int]]
    expert_offset: int
    rows: int
    expert_counts: list[int]


class EPPlan:
    """Host routing metadata shared by forward and backward schedules."""

    def __init__(self, send_counts: list[int], recv_counts: list[int],
                 group: dist.ProcessGroup, max_experts_per_call: int = 32):
        self.group = group
        self.world = dist.get_world_size(group)
        self.experts = len(send_counts) // self.world
        assert len(send_counts) == len(recv_counts) == self.experts * self.world
        self.send = tuple(send_counts)
        self.recv = tuple(recv_counts)
        local_rank = dist.get_rank(group)
        global_rank = dist.get_global_rank(group, local_rank)
        self.hcom = group._get_backend(torch.device("npu")).get_hccl_comm_name(global_rank)
        width = min(max_experts_per_call, 32, 256 // self.world)
        assert width > 0
        expert_totals = [sum(recv_counts[r * self.experts + e] for r in range(self.world))
                         for e in range(self.experts)]
        self.chunks = []
        for start in range(0, self.experts, width):
            stop = min(self.experts, start + width)
            sends = [send_counts[r * self.experts + e]
                     for r in range(self.world) for e in range(start, stop)]
            recvs = [recv_counts[r * self.experts + e]
                     for r in range(self.world) for e in range(start, stop)]
            slices = [(sum(send_counts[:r * self.experts + start]),
                       sum(send_counts[r * self.experts + start:r * self.experts + stop]))
                      for r in range(self.world)]
            counts = expert_totals[start:stop]
            self.chunks.append(ExpertChunk(start, stop, sends, recvs, slices,
                               sum(expert_totals[:start]), sum(counts), counts))

    def source_chunk(self, tensor: torch.Tensor, chunk: ExpertChunk) -> torch.Tensor:
        if len(self.chunks) == 1:
            return tensor
        return torch.cat([tensor.narrow(0, start, count)
                          for start, count in chunk.source_slices], dim=0)

    def expert_chunk(self, tensor: torch.Tensor, chunk: ExpertChunk) -> torch.Tensor:
        return tensor.narrow(0, chunk.expert_offset, chunk.rows)

    def join_source(self, outputs: list[torch.Tensor]) -> torch.Tensor:
        if len(outputs) == 1:
            return outputs[0]
        pieces = []
        for rank in range(self.world):
            for output, chunk in zip(outputs, self.chunks):
                experts = chunk.stop - chunk.start
                start = sum(chunk.send[:rank * experts])
                count = sum(chunk.send[rank * experts:(rank + 1) * experts])
                pieces.append(output.narrow(0, start, count))
        return torch.cat(pieces, dim=0)

    def offsets(self, device: torch.device) -> list[torch.Tensor]:
        return [torch.tensor(chunk.expert_counts, device=device, dtype=torch.int64).cumsum(0)
                for chunk in self.chunks]


def _quantize(tensor, limit, group=None):
    payload, scale = hifloat8_dynamic_quant(tensor.contiguous(), dst_type_max=limit)
    scale = scale.reshape(1)
    if group is not None:
        del payload
        dist.all_reduce(scale, op=dist.ReduceOp.MAX, group=group)
        payload = hifloat8_static_quant(tensor.contiguous(), scale)
    return payload, scale


def _prepare(tensor, limit, mode, group=None):
    if mode == "hif8":
        return _quantize(tensor, limit, group)
    return tensor.contiguous(), None


def _dispatch_gmm(x, weight, x_scale, weight_scale, plan, chunk, mode,
                  output_dtype, payload, transpose_weight=False):
    if mode == "hif8":
        if transpose_weight:
            weight = weight.transpose(-1, -2).contiguous()
        return torch_npu.npu_alltoallv_quant_gmm(
            x, weight, x_scale, weight_scale, plan.hcom, plan.world,
            chunk.send, chunk.recv, output_dtype,
            gmm_x_quant_mode=1, gmm_weight_quant_mode=1,
            gmm_x_dtype=torch_npu.hifloat8, gmm_weight_dtype=torch_npu.hifloat8,
            permute_out_flag=payload)
    return torch_npu.npu_alltoallv_gmm(
        x, weight, plan.hcom, plan.world, chunk.send, chunk.recv,
        trans_gmm_weight=transpose_weight, permute_out_flag=payload)


def _gmm_combine(x, weight, x_scale, weight_scale, plan, chunk, mode,
                 output_dtype, transpose_weight=False):
    if mode == "hif8":
        if transpose_weight:
            weight = weight.transpose(-1, -2).contiguous()
        return torch_npu.npu_quant_gmm_alltoallv(
            x, weight, x_scale, weight_scale, plan.hcom, plan.world,
            chunk.recv, chunk.send, output_dtype,
            gmm_x_quant_mode=1, gmm_weight_quant_mode=1,
            gmm_x_dtype=torch_npu.hifloat8, gmm_weight_dtype=torch_npu.hifloat8)
    return torch_npu.npu_gmm_alltoallv(
        x, weight, plan.hcom, plan.world, chunk.recv, chunk.send,
        trans_gmm_weight=transpose_weight)


def _weight_grad(x, grad, x_scale, grad_scale, offsets, mode, dtype):
    if mode == "hif8":
        return _grouped_mm(x.t(), grad, x_scale, grad_scale, offsets,
                           group_type=2, output_dtype=dtype)
    return torch_npu.npu_grouped_matmul(
        [x.t()], [grad], group_list=offsets, group_type=2,
        group_list_type=0, split_item=3, output_dtype=dtype)[0]


class DispatchGroupedLinear(torch.autograd.Function):
    """Dispatch tokens and compute FC1 while retaining the received payload."""

    @staticmethod
    def forward(ctx, inputs, weight, plan, mode, retain):
        ctx.plan, ctx.mode = plan, mode
        ctx.input_dtype, ctx.weight_dtype = inputs.dtype, weight.dtype
        xq, xs = _prepare(inputs, 15., mode, plan.group)
        wq, ws = _prepare(weight.to(inputs.dtype), 15., mode)
        outputs, payloads = [], []
        for chunk in plan.chunks:
            output, _, received = _dispatch_gmm(
                plan.source_chunk(xq, chunk), wq[chunk.start:chunk.stop],
                xs, ws, plan, chunk, mode, inputs.dtype,
                payload=retain and ctx.needs_input_grad[1])
            outputs.append(output)
            payloads.append(received)
        if retain:
            offsets = plan.offsets(inputs.device)
            ctx.save_for_backward(wq, ws, xs, *payloads, *offsets)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        plan, mode = ctx.plan, ctx.mode
        count = len(plan.chunks)
        saved = ctx.saved_tensors
        wq, ws, xs = saved[:3]
        payloads, offsets = saved[3:3 + count], saved[3 + count:]
        dyq, dys = _prepare(grad_output.contiguous(), 224., mode)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            outputs = []
            for chunk in plan.chunks:
                output, _ = _gmm_combine(
                    plan.expert_chunk(dyq, chunk), wq[chunk.start:chunk.stop],
                    dys, ws, plan, chunk, mode, ctx.input_dtype, transpose_weight=True)
                outputs.append(output)
            dx = plan.join_source(outputs)
        if ctx.needs_input_grad[1]:
            gradients = [_weight_grad(payload, plan.expert_chunk(dyq, chunk),
                         xs, dys, offset, mode, ctx.input_dtype)
                         for payload, offset, chunk in zip(payloads, offsets, plan.chunks)]
            dw = gradients[0] if len(gradients) == 1 else torch.cat(gradients, dim=0)
            dw = dw.to(ctx.weight_dtype)
        return dx, dw, None, None, None


class GroupedLinearCombine(torch.autograd.Function):
    """Compute FC2 and return outputs; reuse reverse-dispatched dY for wgrad."""

    @staticmethod
    def forward(ctx, inputs, weight, plan, mode, retain):
        ctx.plan, ctx.mode = plan, mode
        ctx.input_dtype, ctx.weight_dtype = inputs.dtype, weight.dtype
        xq, xs = _prepare(inputs, 15., mode)
        wq, ws = _prepare(weight.to(inputs.dtype), 15., mode)
        outputs = []
        for chunk in plan.chunks:
            output, _ = _gmm_combine(
                plan.expert_chunk(xq, chunk), wq[chunk.start:chunk.stop],
                xs, ws, plan, chunk, mode, inputs.dtype)
            outputs.append(output)
        if retain:
            ctx.save_for_backward(xq, xs, wq, ws, *plan.offsets(inputs.device))
        return plan.join_source(outputs)

    @staticmethod
    def backward(ctx, grad_output):
        plan, mode = ctx.plan, ctx.mode
        xq, xs, wq, ws, *offsets = ctx.saved_tensors
        dyq, dys = _prepare(grad_output.contiguous(), 224., mode, plan.group)
        dx_parts, dw_parts = [], []
        for chunk, offset in zip(plan.chunks, offsets):
            dx, _, received_dy = _dispatch_gmm(
                plan.source_chunk(dyq, chunk), wq[chunk.start:chunk.stop],
                dys, ws, plan, chunk, mode, ctx.input_dtype,
                payload=ctx.needs_input_grad[1], transpose_weight=True)
            dx_parts.append(dx)
            if ctx.needs_input_grad[1]:
                dw_parts.append(_weight_grad(
                    plan.expert_chunk(xq, chunk), received_dy,
                    xs, dys, offset, mode, ctx.input_dtype))
        dx = None
        if ctx.needs_input_grad[0]:
            dx = dx_parts[0] if len(dx_parts) == 1 else torch.cat(dx_parts, dim=0)
        dw = None
        if dw_parts:
            dw = dw_parts[0] if len(dw_parts) == 1 else torch.cat(dw_parts, dim=0)
            dw = dw.to(ctx.weight_dtype)
        return dx, dw, None, None, None
