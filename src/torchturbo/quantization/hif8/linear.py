"""Per-tensor training ranges for dense and grouped HiFloat8 projections."""

from typing import TypeVar

from torchao import hifloat8

from torchturbo.engine.config import QuantizationConfig

from ..modules import gradient_options

_Recipe = TypeVar("_Recipe", hifloat8.HiFloat8LinearConfig, hifloat8.HiFloat8GMMConfig)


def make_recipe(recipe: type[_Recipe], config: QuantizationConfig) -> _Recipe:
    return recipe(
        input_dst_type_max=15.0,
        weight_dst_type_max=15.0,
        grad_dst_type_max=224.0,
        **gradient_options(config, recipe),
    )
