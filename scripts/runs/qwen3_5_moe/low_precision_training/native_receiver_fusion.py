"""Reuse native communication/GMM calls while preserving receiver scales."""
import torch
from . import receiver_grouped_training as receiver
from .fused_grouped_ep import _dispatch_gmm, _gmm_combine

COUNTERS = dict(
    dispatch_bf16=0, dispatch_hif8=0,
    combine_bf16=0, combine_hif8=0, returned_payloads=0,
)
ORIGINALS = None


def ensure_received_mapping(plan, inputs):
    if not hasattr(plan, "received_inverse"):
        receiver.expert_order(
            inputs.new_zeros((sum(plan.recv), 1)), plan
        )


def dispatch_forward(ctx, inputs, weight, plan, mode, retain):
    if mode == "hif8" and plan.receiver_quantizer.overlap_weight_preparation:
        pending = plan.receiver_quantizer.begin_quantization(inputs, 15.)
        with torch.profiler.record_function("flow::quantization::weight_while_destination_max"):
            wq, ws = receiver._prepare(weight.to(inputs.dtype), 15., mode)
        xq, xs = pending.finish()
    else:
        xq, xs = (plan.receiver_quantizer.quantize(inputs, 15.)
            if mode == "hif8" else receiver._prepare(inputs, 15., mode))
        wq, ws = receiver._prepare(weight.to(inputs.dtype), 15., mode)
    outputs, payloads = [], []
    ensure_received_mapping(plan, inputs)
    for chunk in plan.chunks:
        with torch.profiler.record_function("flow::experts::native_receiver_dispatch"):
            output, _, received = _dispatch_gmm(
                plan.source_chunk(xq, chunk),
                wq[chunk.start:chunk.stop],
                xs, ws, plan, chunk, mode, inputs.dtype, payload=retain,
            )
        outputs.append(output)
        if retain:
            payloads.append(received)
            COUNTERS["returned_payloads"] += 1
    del xq
    result = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    ctx.working_weight_gradient_bytes = weight.numel() * inputs.element_size()
    ctx.plan, ctx.mode = plan, mode
    ctx.input_dtype, ctx.weight_dtype = inputs.dtype, weight.dtype
    if retain:
        received = (
            payloads[0] if len(payloads) == 1 else torch.cat(payloads, dim=0)
        )
        ctx.requantize_weight = mode == "hif8" and weight.dtype == inputs.dtype
        ctx.save_for_backward(
            received, weight if ctx.requantize_weight else wq,
            xs, ws, receiver.offsets(plan, inputs.device),
        )
    COUNTERS["dispatch_" + mode] += 1
    return result


def combine_forward(ctx, inputs, weight, plan, mode, retain):
    ctx.pending_sender_quantization = None
    xq, xs = receiver._prepare(inputs, 15., mode)
    wq, ws = receiver._prepare(weight.to(inputs.dtype), 15., mode)
    outputs = []
    for chunk in plan.chunks:
        with torch.profiler.record_function("flow::experts::native_receiver_combine"):
            output, _ = _gmm_combine(
                plan.expert_chunk(xq, chunk),
                wq[chunk.start:chunk.stop],
                xs, ws, plan, chunk, mode, inputs.dtype,
            )
        outputs.append(output)
    ctx.plan, ctx.mode = plan, mode
    ctx.input_dtype, ctx.weight_dtype = inputs.dtype, weight.dtype
    if retain:
        ctx.requantize_weight = mode == "hif8" and weight.dtype == inputs.dtype
        ctx.save_for_backward(
            xq, weight if ctx.requantize_weight else wq,
            xs, ws, receiver.offsets(plan, inputs.device),
        )
    COUNTERS["combine_" + mode] += 1
    return plan.join_source(outputs)


def install_native_receiver_fusion():
    global ORIGINALS
    if ORIGINALS is not None:
        raise RuntimeError("Native receiver fusion already installed")
    ORIGINALS = (receiver.ReceiverDispatch.forward, receiver.ReceiverCombine.forward)
    receiver.ReceiverDispatch.forward = staticmethod(dispatch_forward)
    receiver.ReceiverCombine.forward = staticmethod(combine_forward)


def remove_native_receiver_fusion():
    global ORIGINALS
    if ORIGINALS is not None:
        receiver.ReceiverDispatch.forward = staticmethod(ORIGINALS[0])
        receiver.ReceiverCombine.forward = staticmethod(ORIGINALS[1])
        ORIGINALS = None
