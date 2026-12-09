"""Batch existing FSDP weight-statistic collectives without changing kernels."""
from __future__ import annotations
from contextvars import ContextVar
from contextlib import contextmanager
from functools import wraps
from importlib import import_module
import torch
import torch.distributed as dist
from torchao_npu.features.distributed.pre_quant_weight import PreQuantWeight
from . import hif8_weight_all_gather as protocol

_ACTIVE_SCALES: ContextVar = ContextVar("hif8_fsdp_unit_scales",default=None)
COUNTERS=dict(groups=0,parameters=0,max_all_reduce_calls=0,max_all_reduce_elements=0,calibration_cache_hits=0,global_groups=0,global_parameters=0)
_CALIBRATION_CACHE=None
_STATS_STREAMS={}
_INSTALLED=False

@contextmanager
def calibration_scope(model=None):
    """Keep scalar scales for one forward/backward transaction with fixed weights.

    The cache is shared with autograd workers. Nested scopes share its lifetime.
    Parameter payloads and FP32 master weights are never cached here.
    """
    global _CALIBRATION_CACHE
    if _CALIBRATION_CACHE is not None:
        yield
        return
    _CALIBRATION_CACHE={}
    try:
        if model is not None:prefill_model_statistics(model)
        yield
    finally:_CALIBRATION_CACHE=None

@torch.no_grad()
def prefill_model_statistics(model):
    """Prepare all scales once per mesh group while model work can use the main stream."""
    from torch.distributed.fsdp import FSDPModule
    groups={};seen=set()
    for module in model.modules():
        if not isinstance(module,FSDPModule):continue
        owner=module._get_fsdp_state()._fsdp_param_group
        if owner is None or id(owner) in seen:continue
        seen.add(id(owner))
        for parameter in owner.fsdp_params:
            local=parameter._sharded_local_tensor
            if not isinstance(local,PreQuantWeight):continue
            quantizer=local._quantizer
            if not isinstance(quantizer,protocol.HiFloat8WeightQuantizer):continue
            source=local._tensor
            if source.device.type!="npu":continue
            mesh=parameter.shard_mesh_from_root
            if mesh is None or mesh.size()==1:
                continue
            group=mesh.get_group()
            groups.setdefault((group,source.dtype,source.device),[]).append((quantizer,source))
    for (group,dtype,device),entries in groups.items():
        if device not in _STATS_STREAMS:_STATS_STREAMS[device]=torch.npu.Stream(device=device)
        stream=_STATS_STREAMS[device]
        stream.wait_stream(torch.npu.current_stream(device))
        with torch.npu.stream(stream),torch.autocast(device_type="npu",enabled=False):
            maxima=torch.stack([
                torch.linalg.vector_norm(source,ord=float("inf"),dim=-1).amax()
                for _,source in entries])
            if dtype==torch.float32:maxima=maxima.to(torch.bfloat16)
            maxima=maxima.float()
            if group is not None:
                dist.all_reduce(maxima,op=dist.ReduceOp.MAX,group=group)
                COUNTERS["max_all_reduce_calls"]+=1
                COUNTERS["max_all_reduce_elements"]+=len(entries)
            working_dtype=torch.bfloat16 if dtype==torch.float32 else dtype
            values=torch.where(maxima==0,protocol.zero_scale(device,working_dtype),maxima/15.)
            ready=torch.npu.Event();ready.record(stream)
            for index,(quantizer,_) in enumerate(entries):
                _CALIBRATION_CACHE[quantizer]=(values[index:index+1],ready)
            COUNTERS["global_groups"]+=1
            COUNTERS["global_parameters"]+=len(entries)

def maximum_after_cast(source: torch.Tensor) -> torch.Tensor:
    """BF16 rounding is monotone, so cast a maximum instead of the full shard."""
    value=torch.linalg.vector_norm(source,ord=float("inf"),dim=-1).amax()
    if source.dtype==torch.float32:
        value=value.to(torch.bfloat16)
    return value.float()

def install_batched_statistics() -> None:
    global _INSTALLED
    if _INSTALLED:return
    collectives=import_module("torch.distributed.fsdp._fully_shard._fsdp_collectives")
    original_inputs=collectives._get_param_all_gather_inputs
    original_quantizer=protocol.HiFloat8WeightQuantizer.__call__

    @wraps(original_quantizer)
    def quantize(self,tensor):
        mesh=protocol._ACTIVE_MESH.get()
        if mesh is None or mesh.size()==1:
            return original_quantizer(self,tensor)
        scales=_ACTIVE_SCALES.get()
        scale=None if scales is None else scales.get(self)
        if scale is None and _CALIBRATION_CACHE is not None:
            cached=_CALIBRATION_CACHE.get(self)
            if cached is not None:
                scale,ready=cached
                current=torch.npu.current_stream(scale.device)
                current.wait_event(ready);scale.record_stream(current)
                COUNTERS["calibration_cache_hits"]+=1
        if scale is None:
            return original_quantizer(self,tensor)
        payload=protocol._ORIGINAL_STATIC(tensor.contiguous(),scale)
        self.calls+=1
        protocol._COUNTERS["quantizer_calls"]+=1
        return payload,scale,payload,scale

    @torch.no_grad()
    @wraps(original_inputs)
    def get_inputs(parameters):
        groups={}
        for parameter in parameters:
            if parameter.sharded_state.name!="SHARDED":continue
            local=parameter._sharded_local_tensor
            if not isinstance(local,PreQuantWeight):continue
            quantizer=local._quantizer
            if not isinstance(quantizer,protocol.HiFloat8WeightQuantizer):continue
            source=local._tensor
            if source.device.type!="npu":continue
            mesh=parameter.shard_mesh_from_root
            if mesh is None or mesh.size()==1:continue
            group=mesh.get_group()
            working_dtype=torch.bfloat16 if source.dtype==torch.float32 else source.dtype
            groups.setdefault((group,working_dtype),[]).append((quantizer,source))
        if not groups:
            return original_inputs(parameters)
        scales={}
        with torch.autocast(device_type="npu",enabled=False):
            for (group,dtype),entries in groups.items():
                missing=[]
                for quantizer,source in entries:
                    cached=None if _CALIBRATION_CACHE is None else _CALIBRATION_CACHE.get(quantizer)
                    if cached is None:
                        missing.append((quantizer,source))
                    else:
                        value,ready=cached
                        current=torch.npu.current_stream(value.device)
                        current.wait_event(ready)
                        value.record_stream(current)
                        scales[quantizer]=value
                        COUNTERS["calibration_cache_hits"]+=1
                if not missing:continue
                maxima=torch.stack([maximum_after_cast(source) for _,source in missing])
                dist.all_reduce(maxima,op=dist.ReduceOp.MAX,group=group)
                values=torch.where(maxima==0,protocol.zero_scale(maxima.device,dtype),maxima/15.)
                ready=None
                if _CALIBRATION_CACHE is not None:
                    ready=torch.npu.Event()
                    ready.record(torch.npu.current_stream(values.device))
                for index,(quantizer,_) in enumerate(missing):
                    scale=values[index:index+1]
                    scales[quantizer]=scale
                    if _CALIBRATION_CACHE is not None:_CALIBRATION_CACHE[quantizer]=(scale,ready)
                COUNTERS["groups"]+=1
                COUNTERS["parameters"]+=len(missing)
                COUNTERS["max_all_reduce_calls"]+=1
                COUNTERS["max_all_reduce_elements"]+=len(missing)
        token=_ACTIVE_SCALES.set(scales)
        try:return original_inputs(parameters)
        finally:_ACTIVE_SCALES.reset(token)

    collectives._get_param_all_gather_inputs=get_inputs
    protocol.HiFloat8WeightQuantizer.__call__=quantize
    _INSTALLED=True
