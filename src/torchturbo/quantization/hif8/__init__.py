"""Convert dense and grouped HiFloat8 modules in one TorchAO pass."""

from torch import nn
from torchao import hifloat8
from torchao.quantization import quantize_

from torchturbo.engine.config import QuantizationConfig
from torchturbo.models.modules.moe.experts import GroupedMLP

from .expert import prepare_experts
from .linear import make_recipe


def convert(
    model: nn.Module, config: QuantizationConfig, linears: set[str], experts: dict[str, GroupedMLP],
) -> None:
    recipe = hifloat8.HiFloat8Config(
        linear_config=make_recipe(hifloat8.HiFloat8LinearConfig, config) if linears else None,
        grouped_config=make_recipe(hifloat8.HiFloat8GMMConfig, config) if experts else None,
    )
    targets = linears | prepare_experts(experts)
    quantize_(model, recipe, filter_fn=lambda module, fqn: fqn in targets)
