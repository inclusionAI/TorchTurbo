"""Reuse HiFloat8 weight transport through existing TorchAO FSDP hooks."""
from __future__ import annotations

from contextvars import ContextVar
from functools import lru_cache
from types import SimpleNamespace
from typing import Any
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from torchao_npu.features.distributed import pre_quant_weight as pre
from torchao_npu.features.distributed import post_quant_weight as post
from torchao_npu.features.distributed.pre_quant_weight import PreQuantWeight
from torchao_npu.features.distributed.post_quant_weight import PostQuantWeight
from torchao_npu.ops.npu import hifloat8_dynamic_quant, hifloat8_static_quant

_ACTIVE_MESH: ContextVar = ContextVar("hif8_all_gather_mesh")
_ORIGINAL_DYNAMIC = hifloat8_dynamic_quant
_ORIGINAL_STATIC = hifloat8_static_quant
_ORIGINAL_PRE_GATHER = PreQuantWeight.fsdp_pre_all_gather
_ORIGINAL_PACK = pre._to_bf16_comm
_INSTALLED = False
_COUNTERS = dict(quantizer_calls=0, communicated_bytes=0, cached_weight_reads=0, local_dynamic_calls=0)

@lru_cache(maxsize=None)
def zero_scale(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    _,scale=_ORIGINAL_DYNAMIC(
        torch.zeros((1,128),device=device,dtype=dtype),dst_type_max=15.)
    return scale.reshape(1)


class HiFloat8WeightQuantizer:
    """Return one transpose-invariant payload for either FSDP weight phase."""

    def __init__(self, name: str) -> None:
        self.name=name
        self.calls=0

    def __call__(self, tensor: torch.Tensor) -> tuple:
        mesh=_ACTIVE_MESH.get()
        if (mesh is None or mesh.size()==1) and tensor.dtype in (torch.bfloat16,torch.float16):
            with torch.autocast(device_type="npu",enabled=False):
                payload,scale=_ORIGINAL_DYNAMIC(tensor.contiguous(),dst_type_max=15.)
            self.calls+=1
            _COUNTERS["quantizer_calls"]+=1
            _COUNTERS["local_dynamic_calls"]+=1
            return payload,scale,payload,scale
        with torch.autocast(device_type="npu",enabled=False):
            rows=tensor.reshape(-1,tensor.shape[-1])
            maximum=torch.linalg.vector_norm(rows,ord=float("inf"),dim=1).amax().float()
        if mesh is not None and mesh.size()>1:
            dist.all_reduce(maximum,op=dist.ReduceOp.MAX,group=mesh.get_group())
        scale=torch.where(maximum==0,zero_scale(tensor.device,tensor.dtype),
                          maximum/15.).reshape(1)
        payload=_ORIGINAL_STATIC(tensor.contiguous(),scale)
        self.calls+=1
        _COUNTERS["quantizer_calls"]+=1
        return payload,scale,payload,scale


def pack_bytes(tensor: torch.Tensor) -> tuple:
    """Pack FP32 scales as well as byte payloads into a BF16 communication view."""
    if tensor.element_size()==1:
        return _ORIGINAL_PACK(tensor)
    data=tensor.contiguous().reshape(-1).view(torch.uint8)
    # The upstream inverse helper interprets this count as bytes before casting
    # back to original_dtype. MX E8M0 has one byte per element; HiFloat8 SF is FP32.
    return data.view(torch.bfloat16),data.numel(),tensor.dtype,tensor.shape


def pre_all_gather(
    self: PreQuantWeight, mesh: Any, orig_size: torch.Size,
    contiguous_orig_stride: tuple[int,...], module: torch.nn.Module, mp_policy: Any,
) -> tuple:
    if not isinstance(self._quantizer,HiFloat8WeightQuantizer):
        return _ORIGINAL_PRE_GATHER(self,mesh,orig_size,contiguous_orig_stride,module,mp_policy)
    token=_ACTIVE_MESH.set(mesh)
    try:
        outputs,metadata=_ORIGINAL_PRE_GATHER(self,mesh,orig_size,contiguous_orig_stride,module,mp_policy)
    finally:
        _ACTIVE_MESH.reset(token)
    _COUNTERS["communicated_bytes"]+=sum(x.numel()*x.element_size() for x in outputs)
    return outputs,metadata


def pair(weight: PostQuantWeight) -> tuple[torch.Tensor,torch.Tensor]:
    """Either phase holds the identical per-tensor HiFloat8 representation."""
    if weight._weight_fwd is not None:
        data,scale=weight._weight_fwd,weight._scale_fwd
    else:
        data,scale=weight._weight_bwd,weight._scale_bwd
    if scale.dtype!=torch.float32 or data.dtype!=torch.uint8:
        raise TypeError("Expected a HiFloat8 payload and FP32 per-tensor scales")
    # All ranks used the same MAX-reduced scale before quantization.
    return data,scale.reshape(-1)[:1]


def is_hif8(weight: PostQuantWeight) -> bool:
    scale=weight._scale_fwd if weight._weight_fwd is not None else weight._scale_bwd
    return scale.dtype==torch.float32


def cached_dynamic(
    tensor: torch.Tensor, *, dst_type_max: float | None=None,
) -> tuple[torch.Tensor,torch.Tensor]:
    if not isinstance(tensor,PostQuantWeight):
        return _ORIGINAL_DYNAMIC(tensor,dst_type_max=dst_type_max)
    if dst_type_max!=15.:
        raise ValueError("The HiFloat8 LP-AG prototype calibrates weights at range 15")
    _COUNTERS["cached_weight_reads"]+=1
    return pair(tensor)


def cached_static(tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if not isinstance(tensor,PostQuantWeight):
        return _ORIGINAL_STATIC(tensor,scale)
    _COUNTERS["cached_weight_reads"]+=1
    return pair(tensor)[0]


def post_transpose(operator: Any, args: tuple, kwargs: dict | None=None) -> PostQuantWeight:
    source=args[0]
    if not is_hif8(source):
        raise NotImplementedError("This metadata view extension is specific to HiFloat8")
    forward=None if source._weight_fwd is None else operator(source._weight_fwd,*args[1:],**(kwargs or {}))
    backward=None if source._weight_bwd is None else operator(source._weight_bwd,*args[1:],**(kwargs or {}))
    return PostQuantWeight(forward,source._scale_fwd,backward,source._scale_bwd,source._orig_dtype)


def post_copy(operator: Any, args: tuple, kwargs: dict | None=None) -> PostQuantWeight:
    source=args[0]
    if not is_hif8(source):
        raise NotImplementedError("This metadata copy extension is specific to HiFloat8")
    options=kwargs or {}
    dtype=options.get("dtype",source._orig_dtype)
    destination=options.get("device",source.device)
    def move(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value.to(device=destination,non_blocking=options.get("non_blocking",False))
    return PostQuantWeight(move(source._weight_fwd),move(source._scale_fwd),
                           move(source._weight_bwd),move(source._scale_bwd),dtype)


def install_protocol() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from importlib import import_module
    hifloat8_tensor=import_module("torchao_npu.features.training.hifloat8.hifloat8_tensor")
    hifloat8_gmm=import_module("torchao_npu.features.training.hifloat8.hifloat8_gmm")
    PreQuantWeight.fsdp_pre_all_gather=pre_all_gather
    pre._to_bf16_comm=pack_bytes
    post.OPS_TABLE[torch.ops.aten.transpose.int]=post_transpose
    post.OPS_TABLE[torch.ops.aten.t.default]=post_transpose
    post.OPS_TABLE[torch.ops.aten._to_copy.default]=post_copy
    hifloat8_tensor.hifloat8_dynamic_quant=cached_dynamic
    hifloat8_gmm.hifloat8_dynamic_quant=cached_dynamic
    hifloat8_gmm.hifloat8_static_quant=cached_static
    _INSTALLED=True


def master_tensor(parameter: torch.Tensor) -> torch.Tensor:
    local=parameter.to_local() if isinstance(parameter,DTensor) else parameter
    return local._tensor if isinstance(local,PreQuantWeight) else local


def wrap_weight(module: torch.nn.Module, attribute: str, name: str) -> HiFloat8WeightQuantizer:
    parameter=module._parameters[attribute]
    local=parameter.to_local() if isinstance(parameter,DTensor) else parameter
    if isinstance(local,PreQuantWeight):
        return local._quantizer
    if not local.is_contiguous():
        raise ValueError("The LP-AG experiment requires a contiguous master parameter")
    quantizer=HiFloat8WeightQuantizer(name)
    config=SimpleNamespace(fsdp_low_precision_all_gather_mode="on-demand")
    wrapped_local=PreQuantWeight(local.detach(),quantizer,config,local.dtype,name=name)
    if isinstance(parameter,DTensor):
        wrapped_tensor=DTensor.from_local(
            wrapped_local,parameter.device_mesh,parameter.placements,
            run_check=False,shape=parameter.shape,stride=parameter.stride())
    else:
        wrapped_tensor=wrapped_local
    wrapped=torch.nn.Parameter(wrapped_tensor,requires_grad=parameter.requires_grad)
    # Preserve references held by the model/FQN maps and keep the master storage.
    torch.utils.swap_tensors(parameter,wrapped)
    return quantizer


def wrap_loaded_tensor(value: torch.Tensor, name: str) -> torch.Tensor:
    """Preserve the selected wrapper when assign=True replaces a meta parameter."""
    local=value.to_local() if isinstance(value,DTensor) else value
    if isinstance(local,PreQuantWeight):
        return value
    config=SimpleNamespace(fsdp_low_precision_all_gather_mode="on-demand")
    wrapped=PreQuantWeight(local,HiFloat8WeightQuantizer(name),config,local.dtype,name=name)
    if isinstance(value,DTensor):
        return DTensor.from_local(wrapped,value.device_mesh,value.placements,
            run_check=False,shape=value.shape,stride=value.stride())
    return wrapped


def preserve_loaded_weights(model: torch.nn.Module, names: tuple[str,...]) -> None:
    """Wrap incoming sharded tensors before FSDP's existing post-load reset."""
    if hasattr(model,"_tt_hif8_weight_load_handle"):
        return
    def prepare(module: torch.nn.Module, state_dict: dict, prefix: str, *args: Any) -> None:
        for name in names:
            key=prefix+name
            if key in state_dict:
                state_dict[key]=wrap_loaded_tensor(state_dict[key],name)
    model._tt_hif8_weight_load_handle=model.register_load_state_dict_pre_hook(prepare)


def wrap_quantized_model(model: torch.nn.Module) -> list[dict]:
    """Wrap the weights selected by the existing HiFloat8 conversion."""
    from torchao_npu.features.training.hifloat8.hifloat8_linear import HiFloat8Linear
    from torchturbo.models.modules.moe.experts import GroupedMLP
    records=[]
    for fqn, module in model.named_modules():
        if not isinstance(module, GroupedMLP):
            continue
        config = module.quantization_config
        if config is None or config.format != "hif8" or not (config.dgrad and config.wgrad):
            continue
        for attribute in ("fc1_linear", "fc2_linear"):
            owner = module.get_submodule(attribute)
            name = f"{fqn}.{attribute}.weight" if fqn else f"{attribute}.weight"
            parameter = owner.weight
            identity = id(parameter)
            source = master_tensor(parameter)
            pointer = source.data_ptr()
            wrap_weight(owner, "weight", name)
            assert id(owner.weight) == identity
            assert master_tensor(owner.weight).data_ptr() == pointer
            records.append(dict(parameter=name, shape=list(parameter.shape),
                                master_dtype=str(parameter.dtype), requires_grad=parameter.requires_grad,
                                parameter_identity_preserved=True, master_storage_preserved=True))
    if records:
        preserve_loaded_weights(model,tuple(record["parameter"] for record in records))
    return records


def counters() -> dict[str,int]:
    return dict(_COUNTERS)
