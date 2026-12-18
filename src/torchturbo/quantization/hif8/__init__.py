"""Convert dense and grouped HiFloat8 modules in one TorchAO pass."""

from torch import nn

from torchturbo.engine.config import QuantizationConfig
from torchturbo.models.modules.moe.experts import GroupedMLP

from .ep_fusion import enable_ep_fusion
from .expert import prepare_experts

__all__ = ["convert", "enable_ep_fusion"]


def convert(
    model: nn.Module, config: QuantizationConfig, linears: set[str], experts: dict[str, GroupedMLP],
) -> None:
    from torchao import hifloat8
    from torchao.quantization import quantize_

    from .linear import make_recipe

    recipe = hifloat8.HiFloat8Config(
        linear_config=make_recipe(hifloat8.HiFloat8LinearConfig, config) if linears else None,
        grouped_config=make_recipe(hifloat8.HiFloat8GMMConfig, config) if experts else None,
    )
    targets = linears | prepare_experts(experts)
    quantize_(model, recipe, filter_fn=lambda module, fqn: fqn in targets)
