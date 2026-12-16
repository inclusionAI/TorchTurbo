"""Apply a shared MXFP8 block-32 recipe to the selected projections."""

from torch import nn
from torchao.quantization import quantize_

from torchturbo.engine.config import QuantizationConfig
from torchturbo.models.modules.moe.experts import GroupedMLP

from .expert import MXFP8GroupedGemm
from .linear import make_recipe


def convert(
    model: nn.Module, config: QuantizationConfig, linears: set[str], experts: dict[str, GroupedMLP],
) -> None:
    recipe = make_recipe(config)
    if linears:
        quantize_(model, recipe, filter_fn=lambda module, fqn: fqn in linears)
    for module in experts.values():
        module.fc1_linear.grouped_gemm = MXFP8GroupedGemm(recipe)
        module.fc2_linear.grouped_gemm = MXFP8GroupedGemm(recipe)
