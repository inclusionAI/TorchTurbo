"""Keep expert routing and packed weight ownership in TorchTurbo."""

import torch
from torch import nn
from torchao import mxfp8

from torchturbo.ops import ops


class MXFP8GroupedGemm(nn.Module):
    """Apply only the grouped projection of the TorchAO expert recipe."""

    def __init__(self, recipe: mxfp8.MXFP8LinearConfig) -> None:
        super().__init__()
        self.recipe = recipe

    def forward(self, x: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return ops.mxfp8_grouped_matmul(x, weight, offsets, recipe=self.recipe)
