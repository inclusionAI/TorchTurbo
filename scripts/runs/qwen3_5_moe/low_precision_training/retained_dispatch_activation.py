"""Retain FC1 autograd activations and reuse existing received payloads."""
from typing import Any
from torchao_npu.features.distributed.post_quant_weight import PostQuantWeight
import torch
from torch.autograd.function import once_differentiable
from .receiver_grouped_training import ReceiverDispatch, gmm, rank_order, exchange
from .fused_grouped_ep import _prepare, _weight_grad
from torchao_npu.features.training.hifloat8.hifloat8_gmm import _quantize_grouped
from .recompute_dispatch_activation import RETURN_WGRAD_COUNTERS

class RetainedDispatch(ReceiverDispatch):
    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        received,weight,xs,ws,ends=ctx.saved_tensors
        wq=weight
        if ctx.requantize_weight:
            wq,_=_quantize_grouped(weight,None,scale=ws)
        dyq,dys=_prepare(grad_output.contiguous(),224.,ctx.mode)
        dx=dw=None
        pending=None
        ordered=None
        if ctx.needs_input_grad[0]:
            weight_t=wq.transpose(-1,-2)
            if not isinstance(weight,PostQuantWeight):
                weight_t=weight_t.contiguous()
            del wq
            dx_local=gmm(dyq,weight_t,dys,ws,ends,ctx.mode,ctx.input_dtype)
            del weight_t
            ordered=rank_order(dx_local,ctx.plan)
            del dx_local
            # Bound the live working gradient by the transport buffer size.
            overlap=(ctx.needs_input_grad[1] and
                     ctx.working_weight_gradient_bytes<=ordered.numel()*ordered.element_size())
            if overlap:
                with torch.profiler.record_function("flow::experts::return_start"):
                    dx,pending=exchange(ordered,ctx.plan,reverse=True,async_op=True)
                RETURN_WGRAD_COUNTERS["launched"]+=1
            else:
                dx=exchange(ordered,ctx.plan,reverse=True)
                del ordered
                ordered=None
                RETURN_WGRAD_COUNTERS["skipped"]+=1
        working_dw=None
        try:
            if ctx.needs_input_grad[1]:
                with torch.profiler.record_function("flow::experts::wgrad_while_return"):
                    working_dw=_weight_grad(received,dyq,xs,dys,ends,ctx.mode,ctx.input_dtype)
        finally:
            if pending is not None:
                with torch.profiler.record_function("flow::experts::return_wait"):
                    pending.wait()
                del pending,ordered
        # Cast after releasing the transport input to avoid another live copy.
        if working_dw is not None:
            dw=working_dw.to(ctx.weight_dtype)
        return dx,dw,None,None,None
