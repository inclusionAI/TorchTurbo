import torch
import torch.nn.functional as F
from torch import nn


class LMHead(nn.Linear):
    """Linear output head that can project without updating its own parameters."""

    def forward(self, input: torch.Tensor, *, detach_weight: bool = False) -> torch.Tensor:
        if detach_weight:
            return F.linear(
                input, self.weight.detach(), self.bias.detach() if self.bias is not None else None
            )
        return super().forward(input)
