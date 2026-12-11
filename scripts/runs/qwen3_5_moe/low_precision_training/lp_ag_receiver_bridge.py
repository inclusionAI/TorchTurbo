"""Reuse existing FSDP weight bytes in the existing EP training schedule."""
from __future__ import annotations
from torchao_npu.features.distributed.post_quant_weight import PostQuantWeight
from .hif8_weight_all_gather import cached_dynamic
def install_receiver_bridge() -> None:
    import sys
    assert __package__+".receiver_grouped_training" not in sys.modules
    from . import fused_grouped_ep
    original=fused_grouped_ep._prepare
    def prepare(tensor,limit,mode):
        if isinstance(tensor,PostQuantWeight):
            if mode!="hif8":
                raise ValueError("HiFloat8 weight payload expected")
            return cached_dynamic(tensor,dst_type_max=limit)
        return original(tensor,limit,mode)
    fused_grouped_ep._prepare=prepare
