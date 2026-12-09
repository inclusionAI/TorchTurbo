"""Select original LM-head chunks containing supervision before the unchanged chunked-loss implementation."""
from __future__ import annotations
from contextvars import ContextVar
from importlib import import_module
import math
import torch

_CONTEXT: ContextVar = ContextVar("lm_loss_label_metadata",default=None)
COUNTERS=dict(streams=0,selected_streams=0,input_rows=0,selected_rows=0,metadata_copies=0,dummy_streams=0,supervised_rows=0)
_INSTALLED=False

def install_loss_row_selection() -> None:
    global _INSTALLED
    if _INSTALLED:return
    backend=import_module("torchturbo.engine.backends.fsdp2.backend")
    original_compute=backend.FSDP2Backend.compute_loss
    original_chunk=backend.chunk_loss

    def compute(self,model,inputs,*args,**kwargs):
        if not self.config.loss_chunk.enabled or not model.training or "labels" not in inputs:
            return original_compute(self,model,inputs,*args,**kwargs)
        labels=inputs["labels"]
        cpu_labels=labels.detach().cpu()
        boundaries=inputs.get("cu_seq_lens_q")
        cpu_boundaries=None if boundaries is None else boundaries.detach().cpu()
        COUNTERS["metadata_copies"]+=int(labels.device.type!="cpu")
        if boundaries is not None:COUNTERS["metadata_copies"]+=int(boundaries.device.type!="cpu")
        token=_CONTEXT.set((self,cpu_labels,cpu_boundaries))
        try:return original_compute(self,model,inputs,*args,**kwargs)
        finally:_CONTEXT.reset(token)

    def chunk(hidden_states,labels,**options):
        context=_CONTEXT.get()
        if context is None or any(not value.is_contiguous() for value in hidden_states):
            return original_chunk(hidden_states,labels,**options)
        owner,cpu_labels,boundaries=context
        info=owner.get_sp_info()
        ignore_index=options.get("ignore_index",-100)
        shifted,_,_=owner._prepare_loss_labels(
            [cpu_labels]*len(hidden_states),cpu_labels,
            sp_size=info["sp_size"],sp_group=info["sp_group"],sp_rank=info["sp_rank"],
            num_items_in_batch=None,cu_seq_lens=boundaries,ignore_index=ignore_index)
        hidden_result=[];label_result=[]
        weights=options.get("loss_scale")
        weight_result=[] if weights is not None else None
        chunk_size=options.get("chunk_size",1024)
        for stream,(hidden,label,target) in enumerate(zip(hidden_states,labels,shifted,strict=True)):
            weight=None if weights is None else weights[stream]
            if target.shape!=label.shape:
                return original_chunk(hidden_states,labels,**options)
            keep=(target.reshape(-1)!=ignore_index).nonzero(as_tuple=True)[0]
            count=keep.numel();rows=target.numel()
            COUNTERS["streams"]+=1;COUNTERS["input_rows"]+=rows
            COUNTERS["supervised_rows"]+=count
            if count:
                blocks=torch.div(keep,chunk_size,rounding_mode="floor").unique_consecutive()
                keep=(blocks.unsqueeze(1)*chunk_size+torch.arange(chunk_size,device="cpu").unsqueeze(0)).reshape(-1)
                keep=keep[keep<rows]
                count=keep.numel()
            if count==0 and rows>0:
                # One ignored row preserves zero gradients and optimizer decay.
                keep=torch.zeros(1,dtype=torch.long,device="cpu")
                count=1;select=True
                COUNTERS["dummy_streams"]+=1
            else:
                select=0<count<rows and math.ceil(count/chunk_size)<math.ceil(rows/chunk_size)
            if select:
                if hidden.device.type=="npu":keep=keep.pin_memory()
                indices=keep.to(hidden.device,non_blocking=True)
                hidden=hidden.reshape(1,-1,hidden.shape[-1]).index_select(1,indices)
                label=label.reshape(1,-1).index_select(1,indices)
                if weight is not None:
                    weight=weight.reshape(1,-1).index_select(1,indices)
                COUNTERS["selected_streams"]+=1
            else:count=rows
            COUNTERS["selected_rows"]+=count
            hidden_result.append(hidden);label_result.append(label)
            if weight_result is not None:
                weight_result.append(weight)
        if weight_result is not None:
            options=dict(options,loss_scale=weight_result)
        return original_chunk(hidden_result,label_result,**options)

    backend.FSDP2Backend.compute_loss=compute
    backend.chunk_loss=chunk
    _INSTALLED=True
