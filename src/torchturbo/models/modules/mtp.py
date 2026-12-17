"""MTP utilities shared by Bailing text and vision-language models."""

import torch
import torch.nn.functional as F
from torch import nn


class MTPLinearHead(nn.Linear):
    """Project MTP states with detached weights inside the FSDP module call."""

    def forward(
        self, input: torch.Tensor, *, detach_weight: bool = False
    ) -> torch.Tensor:
        if not detach_weight:
            return super().forward(input)
        bias = self.bias.detach() if self.bias is not None else None
        return F.linear(input, self.weight.detach(), bias)


def project_mtp(
    head: nn.Module, hidden: torch.Tensor, *, detach_weight: bool
) -> torch.Tensor:
    """Keep module hooks active while isolating shared projection gradients."""
    # Chunked loss substitutes Identity and masks weight gradients itself.
    if not detach_weight or isinstance(head, nn.Identity):
        return head(hidden)
    if isinstance(head, MTPLinearHead):
        return head(hidden, detach_weight=True)
    # Preserve the forward semantics of custom output embeddings.
    params = {name: param.detach() for name, param in head.named_parameters()}
    return torch.func.functional_call(head, params, (hidden,))
