"""Convert Linear and native grouped projections before FSDP sharding."""

from __future__ import annotations

from dataclasses import fields
from importlib.util import find_spec
from types import MethodType

from torch import Tensor, nn

from torchturbo.engine.config import QuantizationConfig
from torchturbo.engine.model_fqn import ModelFQNMap, build_model_fqn_map
from torchturbo.engine.utils import match_fqn
from torchturbo.logging import get_logger
from torchturbo.models.modules.moe.experts import GroupedMLP

logger = get_logger(__name__)


def _select_modules(
    model: nn.Module, config: QuantizationConfig, fqn_map: ModelFQNMap,
) -> tuple[set[str], dict[str, GroupedMLP]]:
    linears = set()
    experts = {}
    if find_spec("peft") is not None:
        from peft.tuners.tuners_utils import BaseTunerLayer
    else:
        BaseTunerLayer = None

    for name, path in fqn_map.modules.items():
        if name.rsplit(".", 1)[-1] in {"lm_head", "router", "gate"}:
            continue
        if config.include_fqns and not any(match_fqn(p, name) for p in config.include_fqns):
            continue
        if any(match_fqn(p, name) for p in config.exclude_fqns):
            continue
        module = model.get_submodule(path)
        if BaseTunerLayer is not None and isinstance(module, BaseTunerLayer):
            module = module.base_layer
            path = f"{path}.base_layer" if path else "base_layer"
        if config.linear and type(module) is nn.Linear:
            if module.in_features % 64 == 0 and module.out_features % 64 == 0:
                linears.add(path)
        if config.moe and isinstance(module, GroupedMLP):
            if module.use_te or module.config.moe_virtual_expert_load_balance:
                raise ValueError("FP8 requires native grouped experts without virtual weight banks.")
            if module.config.hidden_size % 64 == 0 and module.config.moe_ffn_hidden_size % 64 == 0:
                experts[path] = module
    return linears, experts


def gradient_options(config: QuantizationConfig, recipe: type) -> dict[str, bool]:
    """Leave the default FP8 backward to TorchAO on releases without switches."""
    if config.dgrad and config.wgrad:
        return {}
    if not {"dgrad", "wgrad"}.issubset(f.name for f in fields(recipe)):
        raise ValueError(f"{recipe.__name__} does not support independent dgrad/wgrad settings.")
    return {"dgrad": config.dgrad, "wgrad": config.wgrad}


def _linear_forward(module: nn.Linear, input: Tensor) -> Tensor:
    # QuantMatmul cannot reduce over zero tokens in the weight gradient.
    if not input.numel():
        return nn.Linear.forward(module, input)
    return module._fp8_forward(input)


def apply_quantization(
    model: nn.Module,
    config: QuantizationConfig,
    *,
    model_fqn_map: ModelFQNMap | None = None,
) -> int:
    """Convert selected modules in place without changing parameter ownership."""
    if not config.enabled:
        return 0
    linears, experts = _select_modules(model, config, model_fqn_map or build_model_fqn_map(model))
    if not linears and not experts:
        return 0

    # Both releases register the training recipes in the torchao namespace.
    if find_spec("torchao_ascend") is not None:
        import torchao_ascend  # noqa: F401
    else:
        import torchao_npu  # noqa: F401

    if config.format == "hif8":
        from .hif8 import convert
    else:
        from .mxfp8 import convert

    convert(model, config, linears, experts)
    for path in linears:
        module = model.get_submodule(path)
        module._fp8_forward = module.forward
        module.forward = MethodType(_linear_forward, module)
    logger.info_rank0(
        "FP8 (%s): converted %d Linear and %d grouped expert modules.",
        config.format, len(linears), len(experts),
    )
    return len(linears) + len(experts)
