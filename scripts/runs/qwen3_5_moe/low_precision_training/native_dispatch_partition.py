"""Keep native dispatch collective grouping consistent across expert-parallel ranks."""
from __future__ import annotations
from typing import Any
import numpy as np

COUNTERS: dict[str,int]=dict(plans=0,unchanged=0,split_plans=0,zero_load_fallbacks=0,original_chunks=0,selected_chunks=0)
EVENTS: list[dict[str,Any]]=[]
_THRESHOLD=20*1024*1024

def _native_group_sizes(experts: int, rows: np.ndarray, world: int, output_features: int) -> np.ndarray:
    if experts<=4:
        return np.ones_like(rows)
    if (experts+3)//4<=4:
        return np.full_like(rows,4)
    small=max(min(experts,128//world,experts//2),1)
    return np.where((rows//world)*output_features<_THRESHOLD,small,4)

def consistent_expert_ranges(global_counts: np.ndarray, output_features: int,
                             initial_ranges: list[tuple[int,int]]) -> list[tuple[int,int]]:
    """Split only ranges whose local-M tiling would disagree across EP ranks."""
    world,_,_=global_counts.shape
    selected=[]
    for start,stop in initial_ranges:
        rows=global_counts[:,:,start:stop].sum(axis=(1,2))
        groups=_native_group_sizes(stop-start,rows,world,output_features)
        if np.any(groups!=groups[0]):
            selected.extend((left,min(left+16,stop)) for left in range(start,stop,16))
        else:
            selected.append((start,stop))
    return selected

def align_plan(plan: Any, global_counts: np.ndarray, output_features: int) -> bool:
    """Retain existing plan metadata while replacing only incompatible expert chunks."""
    COUNTERS["plans"]+=1
    matrix=global_counts.reshape(plan.world,plan.world,plan.experts)
    initial=[(chunk.start,chunk.stop) for chunk in plan.chunks]
    selected=consistent_expert_ranges(matrix,output_features,initial)
    COUNTERS["original_chunks"]+=len(initial)
    COUNTERS["selected_chunks"]+=len(selected)
    if selected==initial:
        COUNTERS["unchanged"]+=1
        return True
    for start,stop in selected:
        loads=matrix[:,:,start:stop].sum(axis=2)
        if not (np.all(loads.sum(axis=0)>0) and np.all(loads.sum(axis=1)>0)):
            COUNTERS["zero_load_fallbacks"]+=1
            return False
    from .fused_grouped_ep import EPPlan
    narrow=EPPlan(list(plan.send),list(plan.recv),plan.group,max_experts_per_call=16)
    chunks={(chunk.start,chunk.stop):chunk for chunk in plan.chunks+narrow.chunks}
    plan.chunks=[chunks[key] for key in selected]
    COUNTERS["split_plans"]+=1
    EVENTS.append(dict(output_features=output_features,world_size=plan.world,
        initial_ranges=initial,selected_ranges=selected,
        source_rows=matrix.sum(axis=(1,2)).tolist()))
    del EVENTS[:-64]
    return True
