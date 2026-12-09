"""Overlap CPU optimizer-state transfers using views of the existing slab."""
from __future__ import annotations
from pathlib import Path
from types import MethodType
from typing import Any
import json,os
import torch
from accelerate.optimizer import AcceleratedOptimizer
from transformers import TrainerCallback
from torchturbo.engine.backends.fsdp2.optimizers.adamw import AdamWSwapMixin,DeviceWorkspace
from torchturbo.runtime import TurboDevice

class SlabRegion:
    """Expose a bounded region without allocating device storage."""
    def __init__(self,owner:DeviceWorkspace,base:int,capacity:int)->None:
        self.owner=owner
        self.base=base
        self.capacity_bytes=capacity

    def view_like(self,offset:int,tensor:torch.Tensor)->torch.Tensor:
        size=tensor.numel()*tensor.element_size()
        if offset+size>self.capacity_bytes:
            raise RuntimeError("Optimizer workspace region exceeded")
        return self.owner.view_like(self.base+offset,tensor)

    @staticmethod
    def align(offset:int)->int:
        return DeviceWorkspace.align(offset)

def pipelined_workspace_step(optimizer:AdamWSwapMixin,params_with_groups:list)->None:
    """Keep AdamW math unchanged and serialize only conflicting slab reuse."""
    owner=optimizer.workspace
    assert owner is not None
    if not params_with_groups:
        return
    # Repeated parameters share CPU destinations and require the native order.
    unique=len({id(param) for param,_ in params_with_groups})==len(params_with_groups)
    half=max(optimizer.param_to_cpu_states_map[param][key].numel()*
             optimizer.param_to_cpu_states_map[param][key].element_size()
             for param,_ in params_with_groups for key in optimizer.state_keys)
    first_size=max(2*owner.align(half),owner.align(owner.capacity_bytes//2))
    remaining=owner.capacity_bytes-first_size
    if not unique or remaining<2*owner.align(1):
        optimizer._workspace_pipeline_native(params_with_groups)
        optimizer._workspace_pipeline_rows.append(dict(pipelined=False,reason="single_region_capacity",
                                                         capacity=owner.capacity_bytes))
        return
    regions=[SlabRegion(owner,0,first_size),
             SlabRegion(owner,first_size,remaining)]
    batches=[]
    index=0
    preferred=0
    try:
        while index<len(params_with_groups):
            optimizer.workspace=regions[preferred]
            entries,next_index=optimizer._stage_workspace_batch(params_with_groups,index)
            if not entries:
                preferred=0
                optimizer.workspace=regions[0]
                entries,next_index=optimizer._stage_workspace_batch(params_with_groups,index)
            if not entries:
                raise RuntimeError("A parameter state cannot fit in the largest workspace region")
            batches.append((preferred,entries))
            index=next_index
            preferred=1-preferred
    finally:
        optimizer.workspace=owner
    h2d=optimizer._workspace_pipeline_h2d
    d2h=optimizer._workspace_pipeline_d2h
    current=torch.npu.current_stream()
    free_events=[None,None]
    ready_events={}
    overlap=0

    def prefetch(batch_index:int)->None:
        region,entries=batches[batch_index]
        with torch.npu.stream(h2d),torch.profiler.record_function("flow::optimizer::state_prefetch"):
            if free_events[region] is not None:
                h2d.wait_event(free_events[region])
            for param,_,state in entries:
                for key in optimizer.state_keys:
                    state[key].copy_(optimizer.param_to_cpu_states_map[param][key],non_blocking=True)
            ready=torch.npu.Event()
            ready.record(h2d)
            ready_events[batch_index]=ready

    prefetch(0)
    for i,(region,entries) in enumerate(batches):
        following=i+1
        different=following<len(batches) and batches[following][0]!=region
        if different:
            prefetch(following)
            overlap+=1
        current.wait_event(ready_events.pop(i))
        with torch.profiler.record_function("flow::optimizer::native_adamw_update"):
            optimizer._step_device_entries(entries)
        updated=torch.npu.Event()
        updated.record(current)
        with torch.npu.stream(d2h),torch.profiler.record_function("flow::optimizer::state_evict"):
            d2h.wait_event(updated)
            for param,_,state in entries:
                for key in optimizer.state_keys:
                    optimizer.param_to_cpu_states_map[param][key].copy_(state[key],non_blocking=True)
            released=torch.npu.Event()
            released.record(d2h)
            free_events[region]=released
        if following<len(batches) and not different:
            prefetch(following)
    # CPU moments are public optimizer state and must be ready on return.
    optimizer.device_runtime.synchronize()
    optimizer._workspace_pipeline_rows.append(dict(pipelined=True,capacity=owner.capacity_bytes,
        regions=[r.capacity_bytes for r in regions],batches=len(batches),
        prefetch_compute_overlap_candidates=overlap,extra_device_buffer_bytes=0))

def install_pipeline(optimizer:AdamWSwapMixin)->None:
    optimizer._workspace_pipeline_native=optimizer._step_on_device_workspace
    optimizer._workspace_pipeline_h2d=torch.npu.Stream()
    optimizer._workspace_pipeline_d2h=torch.npu.Stream()
    optimizer._workspace_pipeline_rows=[]
    optimizer._step_on_device_workspace=MethodType(pipelined_workspace_step,optimizer)

def remove_pipeline(optimizer:AdamWSwapMixin)->None:
    optimizer._step_on_device_workspace=optimizer._workspace_pipeline_native

