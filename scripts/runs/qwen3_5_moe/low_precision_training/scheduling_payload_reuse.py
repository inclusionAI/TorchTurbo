"""Reuse sibling activation payloads at the native quantization API boundary."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from importlib import import_module
from threading import RLock
from types import TracebackType
import torch
from torchao_npu.features.distributed.post_quant_weight import PostQuantWeight

_ACTIVE_SCOPES: ContextVar = ContextVar("hif8_projection_api_scopes",default=())
_PATCH_LOCK=RLock()
_PATCH_OWNERS:set[int]=set()
_PATCH_STATE:tuple|None=None

@dataclass
class ReuseCounters:
    quant_calls:int=0
    reuse_hits:int=0
    reused_payload_bytes:int=0

class ProjectionPayloadScope:
    """Memoize only calls to the existing HiFloat8 dynamic-quantization API."""
    def __init__(self,sources:tuple[torch.Tensor,...],counters:ReuseCounters):
        self.sources=sources
        self.storage_ids={x.untyped_storage()._cdata for x in sources if x.numel()}
        self.counters=counters
        self.cache={}
        self.remaining_consumers=set()
        self.tokens=[]

    def __enter__(self)->ProjectionPayloadScope:
        self.tokens.append(_ACTIVE_SCOPES.set((*_ACTIVE_SCOPES.get(),self)))
        return self

    def __exit__(self,exc_type:type[BaseException]|None,exc:BaseException|None,
                 traceback:TracebackType|None)->bool:
        if not self.tokens:
            raise RuntimeError("Projection scope exit has no matching entry")
        _ACTIVE_SCOPES.reset(self.tokens.pop())
        return False

    def quantize(self,function:Callable,source:torch.Tensor,
                 dst_type_max:float|None)->tuple[torch.Tensor,torch.Tensor]:
        if (torch.is_grad_enabled() or torch.is_inference_mode_enabled()
                or isinstance(source,PostQuantWeight) or not source.numel()):
            return function(source,dst_type_max=dst_type_max)
        storage_id=source.untyped_storage()._cdata
        if storage_id not in self.storage_ids:
            return function(source,dst_type_max=dst_type_max)
        self.counters.quant_calls+=1
        stream_id=torch.npu.current_stream(source.device).npu_stream if source.device.type=="npu" else None
        key=(storage_id,stream_id,source._version,source.storage_offset(),
             tuple(source.shape),tuple(source.stride()),source.dtype,dst_type_max)
        cached=self.cache.get(key)
        if cached is not None:
            self.counters.reuse_hits+=1
            self.counters.reused_payload_bytes+=sum(x.numel()*x.element_size() for x in cached)
            return cached
        payload=function(source,dst_type_max=dst_type_max)
        self.cache[key]=payload
        return payload

    def clear(self)->None:
        self.cache.clear()
        self.sources=()
        self.storage_ids.clear()

def acquire_quantization_api(owner:object)->None:
    """Share one passive wrapper across installed model scopes."""
    global _PATCH_STATE
    with _PATCH_LOCK:
        if id(owner) in _PATCH_OWNERS:
            raise RuntimeError("Projection API owner was installed twice")
        if _PATCH_STATE is None:
            module=import_module("torchao_npu.features.training.hifloat8.hifloat8_tensor")
            previous=module.hifloat8_dynamic_quant
            @wraps(previous)
            def quantize(tensor:torch.Tensor,*,dst_type_max:float|None=None):
                scopes=_ACTIVE_SCOPES.get()
                if not scopes:
                    return previous(tensor,dst_type_max=dst_type_max)
                return scopes[-1].quantize(previous,tensor,dst_type_max)
            module.hifloat8_dynamic_quant=quantize
            _PATCH_STATE=(module,previous,quantize)
        _PATCH_OWNERS.add(id(owner))

def release_quantization_api(owner:object)->None:
    """Restore the previous API when the last installed model releases it."""
    global _PATCH_STATE
    with _PATCH_LOCK:
        _PATCH_OWNERS.discard(id(owner))
        if not _PATCH_OWNERS and _PATCH_STATE is not None:
            module,previous,quantize=_PATCH_STATE
            if module.hifloat8_dynamic_quant is quantize:
                module.hifloat8_dynamic_quant=previous
            _PATCH_STATE=None

class ProjectionPayloadReuse:
    """Install model-independent sibling scopes on converted HiFloat8 Linear modules."""
    def __init__(self):
        self.counters=ReuseCounters()
        self.handles=[]
        self.groups=[]
        self.api_acquired=False

    def install(self,model:torch.nn.Module)->list[dict]:
        from torchao_npu.features.training.hifloat8.hifloat8_linear import HiFloat8Linear
        if self.handles or self.api_acquired:
            raise RuntimeError("Projection reuse is already installed")
        for name,parent in model.named_modules():
            projections=[(key,child) for key,child in parent.named_children()
                         if isinstance(child,HiFloat8Linear)]
            widths=Counter(child.in_features for _,child in projections)
            projections=[(key,child) for key,child in projections if widths[child.in_features]>1]
            if len(projections)<2:
                continue
            self.groups.append(dict(parent=name,projections=[key for key,_ in projections]))
            frames=ContextVar("projection_payload_frames",default=())
            modes=ContextVar("projection_payload_modes",default=())
            def begin_parent(module,args,kwargs,_frames=frames,_projections=tuple(projections)):
                values=tuple(x for x in (*args,*kwargs.values()) if isinstance(x,torch.Tensor) and x.is_floating_point())
                scope=ProjectionPayloadScope(values,self.counters)
                input_widths={x.shape[-1] for x in values if x.ndim}
                scope.remaining_consumers={id(child) for _,child in _projections if child.in_features in input_widths}
                _frames.set((*_frames.get(),scope))
            def end_parent(module,args,output,_frames=frames):
                stack=_frames.get()
                if stack:
                    stack[-1].clear()
                    _frames.set(stack[:-1])
            def begin_linear(module,args,_frames=frames,_modes=modes):
                stack=_frames.get()
                mode=stack[-1] if stack else None
                _modes.set((*_modes.get(),mode))
                if mode is not None:
                    mode.__enter__()
            def end_linear(module,args,output,_modes=modes):
                stack=_modes.get()
                if stack:
                    mode=stack[-1]
                    _modes.set(stack[:-1])
                    if mode is not None:
                        mode.__exit__(None,None,None)
                        mode.remaining_consumers.discard(id(module))
                        if not mode.remaining_consumers:
                            mode.clear()
            self.handles.extend([parent.register_forward_pre_hook(begin_parent,with_kwargs=True),
                                 parent.register_forward_hook(end_parent,always_call=True)])
            for _,child in projections:
                self.handles.extend([child.register_forward_pre_hook(begin_linear),
                                     child.register_forward_hook(end_linear,always_call=True)])
        if self.groups:
            acquire_quantization_api(self)
            self.api_acquired=True
        return self.groups

    def remove(self)->None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.groups.clear()
        if self.api_acquired:
            release_quantization_api(self)
            self.api_acquired=False
