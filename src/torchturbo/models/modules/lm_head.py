from __future__ import annotations

from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch import nn


class LMHead(nn.Linear):
    """Linear output head that can project without updating its own parameters."""

    @classmethod
    def prepare(cls, model: nn.Module) -> None:
        """Enable detached projections after adapter injection and before sharding."""
        from torchturbo.models.base import TurboModel

        base_model = model
        head_types = {nn.Linear: cls}
        if find_spec("peft") is not None:
            from peft import PeftModel
            from peft.tuners.lora.layer import Linear as LoraLinear

            from torchturbo.engine.peft.lora import LMHeadLoRA

            if isinstance(model, PeftModel):
                base_model = model.get_base_model()
            head_types[LoraLinear] = LMHeadLoRA

        if not isinstance(base_model, TurboModel) or not base_model.supports_mtp_detach_heads:
            raise ValueError(f"{type(base_model).__name__} does not support mtp.detach_heads.")

        head = base_model.get_lm_head()
        if type(head) not in head_types:
            raise TypeError(
                "mtp.detach_heads requires nn.Linear or PEFT LoraLinear lm_head, "
                f"got {type(head).__name__}."
            )
        head.__class__ = head_types[type(head)]
        base_model._enable_mtp_detach_heads()

    def forward(
        self, input: torch.Tensor, *, detach_weight: bool = False
    ) -> torch.Tensor:
        if detach_weight:
            return F.linear(
                input, self.weight.detach(), self.bias.detach() if self.bias is not None else None
            )
        return super().forward(input)
