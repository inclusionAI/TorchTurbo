from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LMHead(nn.Linear):
    """Linear output head that can project without updating its own parameters."""

    def forward(
        self, input: torch.Tensor, *, detach_weight: bool = False
    ) -> torch.Tensor:
        weight = self.weight.detach() if detach_weight else self.weight
        bias = self.bias.detach() if detach_weight and self.bias is not None else self.bias
        return F.linear(input, weight, bias)
