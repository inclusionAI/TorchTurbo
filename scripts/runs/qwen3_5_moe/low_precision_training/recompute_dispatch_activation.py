"""Recompute native FC1/activation while retaining shared transport payloads."""
from __future__ import annotations
from typing import Any,Callable
import torch
from torch.autograd.function import once_differentiable
from .fused_grouped_ep import _prepare,_weight_grad
from .receiver_grouped_training import exchange,expert_order,rank_order,offsets,gmm
from torchao_npu.features.training.hifloat8.hifloat8_gmm import _quantize_grouped

RETURN_WGRAD_COUNTERS = dict(launched=0,skipped=0)

class RecomputeDispatchActivation(torch.autograd.Function):
    """Keep received payloads and replay the activation VJP with its RNG state."""
    @staticmethod
    def forward(ctx: Any,inputs: torch.Tensor,weight: torch.Tensor,probs: torch.Tensor,
                plan: Any,mode: str,retain: bool,activation: Callable) -> torch.Tensor:
        xq,xs=(plan.receiver_quantizer.quantize(inputs,15.)
               if mode=="hif8" else _prepare(inputs,15.,mode))
        wq,ws=_prepare(weight.to(inputs.dtype),15.,mode)
        received=expert_order(exchange(xq,plan),plan)
        del xq
        ends=offsets(plan,inputs.device)
        fc1=gmm(received,wq,xs,ws,ends,mode,inputs.dtype)
        if retain:
            ctx.cpu_rng=torch.get_rng_state()
            ctx.npu_rng=torch.npu.get_rng_state(inputs.device)
            ctx.device_index=inputs.device.index
            ctx.autocast=torch.is_autocast_enabled("npu")
            ctx.autocast_dtype=torch.get_autocast_dtype("npu")
            ctx.activation=activation
            ctx.plan,ctx.mode=plan,mode
            ctx.input_dtype,ctx.weight_dtype=inputs.dtype,weight.dtype
            ctx.working_weight_gradient_bytes=weight.numel()*inputs.element_size()
            ctx.requantize_weight=mode=="hif8" and weight.dtype==inputs.dtype
            ctx.save_for_backward(received,weight if ctx.requantize_weight else wq,
                                  probs,xs,ws,ends)
        return activation(fc1,probs)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any,grad_output: torch.Tensor) -> tuple:
        received,weight,probs,xs,ws,ends=ctx.saved_tensors
        wq=weight
        if ctx.requantize_weight:
            wq,_=_quantize_grouped(weight,None,scale=ws)
        fc1=gmm(received,wq,xs,ws,ends,ctx.mode,ctx.input_dtype)
        with torch.random.fork_rng(devices=[ctx.device_index],device_type="npu"):
            torch.set_rng_state(ctx.cpu_rng)
            torch.npu.set_rng_state(ctx.npu_rng,ctx.device_index)
            with torch.enable_grad(),torch.autocast("npu",enabled=ctx.autocast,dtype=ctx.autocast_dtype):
                activation_input=fc1.detach().requires_grad_(True)
                activation_probs=probs.detach().requires_grad_(ctx.needs_input_grad[2])
                activation_output=ctx.activation(activation_input,activation_probs)
                requested=(activation_input,activation_probs) if ctx.needs_input_grad[2] else (activation_input,)
                gradients=torch.autograd.grad(activation_output,requested,grad_output)
        dy=gradients[0]
        dp=gradients[1] if ctx.needs_input_grad[2] else None
        del fc1,activation_input,activation_probs,activation_output,gradients,requested
        dyq,dys=_prepare(dy.contiguous(),224.,ctx.mode)
        del dy
        dx=dw=None
        pending=None
        ordered=None
        if ctx.needs_input_grad[0]:
            weight_t=wq.transpose(-1,-2).contiguous()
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
        return dx,dw,dp,None,None,None,None
