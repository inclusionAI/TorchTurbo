"""Optional Ascend training kernels scoped to DeepSeek V4.1."""

from collections.abc import Collection
from types import MethodType

import torch

from ...engine.config import EngineConfig, MixedPrecisionPolicy
from ...ops import get_ops, ops
from ...runtime import get_device_runtime
from .configuration_deepseek_v41 import DeepseekV41TextConfig
from .modeling_deepseek_v41 import (
    DeepseekV41Expert,
    DeepseekV41GroupedMLP,
    DeepseekV41RMSNorm,
)


DISPATCH_FUSIONS = {
    "rms_norm": ("rms_norm", "npu_rms_norm"),
    "gated_activation": ("swiglu", "npu_fused_swiglu"),
}


def check_fused_ops(config: DeepseekV41TextConfig, enabled: Collection[str]) -> None:
    """Check the requested normalization and activation kernels."""
    if "rms_norm" in enabled or "gated_activation" in enabled:
        import torch_npu

        if "rms_norm" in enabled and not callable(torch_npu.npu_rms_norm):
            raise RuntimeError("DeepSeek V4.1 requires torch_npu.npu_rms_norm.")
        if "gated_activation" in enabled and not callable(torch_npu.npu_swiglu):
            raise RuntimeError("DeepSeek V4.1 requires torch_npu.npu_swiglu.")


def resolve_fused_ops(config: DeepseekV41TextConfig, engine: EngineConfig) -> tuple[str, ...]:
    """Resolve the compatible training fusions under the Engine auto policy."""
    if engine.mixed_precision is not MixedPrecisionPolicy.BF16:
        return ()

    candidates = ("rms_norm", "gated_activation")
    selected = []
    for name in candidates:
        try:
            if name in DISPATCH_FUSIONS:
                op, provider = DISPATCH_FUSIONS[name]
                if engine.ops.overrides.get(op, provider) != provider:
                    continue
                get_ops().get_impl(op, impl=provider)
            check_fused_ops(config, (name,))
        except (AttributeError, ImportError, OSError, RuntimeError, ValueError):
            continue
        selected.append(name)

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        # Every rank must select the same fusions.
        local = torch.tensor([int(name in selected) for name in candidates],
                             device=get_device_runtime().device, dtype=torch.int32)
        torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.MIN)
        return tuple(name for name, available in zip(candidates, local.tolist(), strict=True) if available)
    return tuple(selected)


def _fused_rms_norm(self, x):
    return ops.rms_norm(x, self.weight.float(), self.variance_epsilon, impl="npu_rms_norm")


def _fused_swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = gate.float(), up.float()
    if limit > 0:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    # The NPU kernel accepts FP32. Keep expert probabilities in FP32 until FC2.
    return ops.swiglu(torch.cat((gate, up), dim=-1), impl="npu_fused_swiglu")


def _fused_shared_activation(self, gate, up):
    return _fused_swiglu(gate, up, self.swiglu_limit)


def _fused_grouped_activation(self, hidden_states, probs):
    if hidden_states.numel() == 0:
        # Experts with no assigned tokens still need a differentiable result.
        return DeepseekV41GroupedMLP.activation_func_with_probs(self, hidden_states, probs)
    gate, up = hidden_states.chunk(2, dim=-1)
    return (_fused_swiglu(gate, up, self.swiglu_limit) * probs).to(hidden_states.dtype)


def install_fused_ops(model: torch.nn.Module, enabled: Collection[str]) -> None:
    """Bind model-local methods without replacing parameters or FSDP units."""
    for module in model.modules():
        if "rms_norm" in enabled and isinstance(module, DeepseekV41RMSNorm):
            module.forward = MethodType(_fused_rms_norm, module)
        if "gated_activation" in enabled:
            if isinstance(module, DeepseekV41Expert):
                module._activate = MethodType(_fused_shared_activation, module)
            if isinstance(module, DeepseekV41GroupedMLP):
                module.activation_func_with_probs = MethodType(_fused_grouped_activation, module)
