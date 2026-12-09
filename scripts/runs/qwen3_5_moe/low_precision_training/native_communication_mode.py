"""Select CANN V2 CCU through existing TorchNPU Python APIs."""
from __future__ import annotations
from functools import wraps
from typing import Any
import torch_npu

NAMES=(
    "npu_alltoallv_gmm",
    "npu_gmm_alltoallv",
    "npu_alltoallv_quant_gmm",
    "npu_quant_gmm_alltoallv",
)
COUNTERS: dict[str,int]={name:0 for name in NAMES}
_INSTALLED=False

def install() -> None:
    """Enable CCU for native expert dispatch/combine in this experiment."""
    global _INSTALLED
    if _INSTALLED:
        return
    for name in NAMES:
        original=torch_npu.__dict__[name]
        def build(function: Any, operation: str) -> Any:
            @wraps(function)
            def call(*args: Any, **kwargs: Any) -> Any:
                requested=kwargs.get("comm_mode")
                if requested not in (None,"ccu"):
                    raise ValueError("The CCU candidate requires consistent communication mode")
                kwargs["comm_mode"]="ccu"
                COUNTERS[operation]+=1
                return function(*args,**kwargs)
            return call
        torch_npu.__dict__[name]=build(original,name)
    _INSTALLED=True
