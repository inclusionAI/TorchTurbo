"""Receiver-equivalent sender payload training around existing native GMMs."""
import torch
import torch.distributed as dist
import torch_npu
from torchturbo.ops.providers.npu.moe_permutation import _TokenPermutation
from .fused_grouped_ep import _prepare, _weight_grad
from torchao_npu.features.training.hifloat8.hifloat8_gmm import _grouped_mm, _quantize_grouped

def exchange(tensor, plan, reverse=False, *, async_op=False):
    sends, recvs = (plan.recv, plan.send) if reverse else (plan.send, plan.recv)
    count, world = plan.experts, plan.world
    input_splits = [sum(sends[i * count:(i + 1) * count]) for i in range(world)]
    output_splits = [sum(recvs[i * count:(i + 1) * count]) for i in range(world)]
    output = tensor.new_empty((sum(recvs), *tensor.shape[1:]))
    work = dist.all_to_all_single(output, tensor.contiguous(), output_splits, input_splits,
                                  group=plan.group, async_op=async_op)
    return (output, work) if async_op else output

def expert_order(tensor, plan):
    # Keep native routing metadata in this invocation's plan. Subsequent
    # gradients reuse the same row mapping without repeating token sorting.
    if not hasattr(plan,"received_inverse"):
        positions=torch.arange(plan.device_expert_order.numel(),device=tensor.device,dtype=torch.int32)
        destinations=torch.empty_like(positions).scatter_(0,plan.device_expert_order,positions)
        indices=torch.repeat_interleave(destinations,plan.device_received_counts.reshape(-1),
            output_size=tensor.shape[0]).unsqueeze(1)
        plan.received_permutation_indices=indices
        values=tensor.view(torch.int8) if tensor.dtype==torch.uint8 else tensor
        output,inverse=_TokenPermutation.apply(values,indices, None)
        inverse=inverse.flatten()
        rows=torch.arange(tensor.shape[0],device=tensor.device,dtype=torch.int64)
        plan.received_inverse=inverse
        plan.expert_gather=torch.empty_like(rows).scatter_(0,inverse.long(),rows)
        return output.view(torch.uint8) if tensor.dtype==torch.uint8 else output
    # Grad-bearing probabilities keep the same saved-tensor contract on replay.
    if tensor.requires_grad:
        output,_=_TokenPermutation.apply(tensor,plan.received_permutation_indices, None)
        return output
    return tensor.index_select(0,plan.expert_gather)

def rank_order(tensor, plan):
    return torch_npu.npu_moe_token_unpermute(tensor,plan.received_inverse)

def offsets(plan, device):
    return plan.device_group_ends

def gmm(inputs, weight, xs, ws, ends, mode, dtype):
    if mode == "hif8":
        return _grouped_mm(inputs, weight, xs, ws, ends, group_type=0, output_dtype=dtype)
    return torch_npu.npu_grouped_matmul([inputs], [weight], group_list=ends,
        group_type=0, group_list_type=0, split_item=3, output_dtype=dtype)[0]

class ReceiverDispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, plan, mode, retain):
        xq, xs = (plan.receiver_quantizer.quantize(inputs, 15.) if mode == "hif8" else _prepare(inputs, 15., mode))
        wq, ws = _prepare(weight.to(inputs.dtype), 15., mode)
        received = exchange(xq, plan)
        del xq
        received = expert_order(received, plan)
        ends = offsets(plan, inputs.device)
        result = gmm(received, wq, xs, ws, ends, mode, inputs.dtype)
        ctx.working_weight_gradient_bytes = weight.numel() * inputs.element_size()
        ctx.plan, ctx.mode, ctx.input_dtype, ctx.weight_dtype = plan, mode, inputs.dtype, weight.dtype
        if retain:
            ctx.requantize_weight = mode == "hif8" and weight.dtype == inputs.dtype
            ctx.save_for_backward(received, weight if ctx.requantize_weight else wq, xs, ws, ends)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        received, weight, xs, ws, ends = ctx.saved_tensors
        dyq, dys = _prepare(grad_output.contiguous(), 224., ctx.mode)
        weight_t = weight.transpose(-1, -2)
        if ctx.requantize_weight:
            weight_t, _ = _quantize_grouped(weight_t, None, scale=ws)
        dx_local = gmm(dyq, weight_t, dys, ws, ends,
                       ctx.mode, ctx.input_dtype)
        del weight_t
        dx = rank_order(dx_local, ctx.plan)
        del dx_local
        dx = exchange(dx, ctx.plan, reverse=True)
        dw = _weight_grad(received, dyq, xs, dys, ends, ctx.mode, ctx.input_dtype).to(ctx.weight_dtype)
        return dx, dw, None, None, None

class ReceiverCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, plan, mode, retain):
        ctx.pending_sender_quantization = None
        xq, xs = _prepare(inputs, 15., mode)
        wq, ws = _prepare(weight.to(inputs.dtype), 15., mode)
        ends = offsets(plan, inputs.device)
        local = gmm(xq, wq, xs, ws, ends, mode, inputs.dtype)
        ctx.plan, ctx.mode, ctx.input_dtype, ctx.weight_dtype = plan, mode, inputs.dtype, weight.dtype
        if retain:
            ctx.requantize_weight = mode == "hif8" and weight.dtype == inputs.dtype
            ctx.save_for_backward(xq, weight if ctx.requantize_weight else wq, xs, ws, ends)
        del wq
        local = rank_order(local, plan)
        result = exchange(local, plan, reverse=True)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        inputs, weight, xs, ws, ends = ctx.saved_tensors
        if ctx.mode == "hif8" and ctx.plan.receiver_quantizer.overlap_weight_preparation:
            pending = ctx.pending_sender_quantization
            ctx.pending_sender_quantization = None
            if pending is None:
                pending = ctx.plan.receiver_quantizer.begin_quantization(grad_output.contiguous(), 224.)
            with torch.profiler.record_function("flow::quantization::weight_while_destination_max"):
                weight_t = weight.transpose(-1, -2)
                if ctx.requantize_weight:
                    weight_t, _ = _quantize_grouped(weight_t, None, scale=ws)
            dyq, dys = pending.finish()
            del pending
            received = exchange(dyq, ctx.plan)
            del dyq
            received = expert_order(received, ctx.plan)
        else:
            dyq, dys = (ctx.plan.receiver_quantizer.quantize(grad_output.contiguous(), 224.) if ctx.mode=="hif8" else _prepare(grad_output.contiguous(),224.,ctx.mode))
            received = exchange(dyq, ctx.plan)
            del dyq
            received = expert_order(received, ctx.plan)
            weight_t = weight.transpose(-1, -2)
            if ctx.requantize_weight:
                weight_t, _ = _quantize_grouped(weight_t, None, scale=ws)
        dx = gmm(received, weight_t, dys, ws, ends,
                 ctx.mode, ctx.input_dtype)
        del weight_t
        dw = _weight_grad(inputs, received, xs, dys, ends, ctx.mode, ctx.input_dtype).to(ctx.weight_dtype)
        return dx, dw, None, None, None
