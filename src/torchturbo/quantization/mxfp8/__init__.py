"""Apply a shared MXFP8 block-32 recipe to the selected projections."""

from torch import nn

from torchturbo.engine.config import QuantizationConfig
from torchturbo.models.modules.moe.experts import GroupedMLP

from .ep_fusion import enable_ep_fusion

__all__ = ["convert", "enable_ep_fusion"]


def convert(
    model: nn.Module, config: QuantizationConfig, linears: set[str], experts: dict[str, GroupedMLP],
) -> None:
    from torchao.quantization import quantize_

    from .expert import MXFP8GroupedGemm
    from .linear import make_recipe

    recipe = make_recipe(config)
    if linears:
        quantize_(model, recipe, filter_fn=lambda module, fqn: fqn in linears)
    for module in experts.values():
        for projection in (module.fc1_linear, module.fc2_linear):
            # TorchAO detaches only the quantization branch of a Parameter.
            # A view would also track the dual-axis quantizer in autograd.
            projection.use_packed_weight = True
            projection.grouped_gemm = MXFP8GroupedGemm(recipe)
