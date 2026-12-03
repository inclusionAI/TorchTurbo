from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


def _output_head(model: nn.Module) -> nn.Module | None:
    getter = getattr(model, "get_lm_head", None)
    return getter() if getter is not None else getattr(model, "lm_head", None)


class DetachedHeadMixin:
    """Marker mixin for output heads supporting ``detach_weight=True``."""


class LMHead(DetachedHeadMixin, nn.Linear):
    """Linear output head that can project without updating its own parameters."""

    @classmethod
    def prepare(cls, model: nn.Module) -> None:
        """Resolve the model's output head and adapt it before LoRA or sharding."""
        head = _output_head(model)
        if type(head) is nn.Linear:
            head.__class__ = cls

    @staticmethod
    @contextmanager
    def bypass(model: nn.Module) -> Iterator[nn.Module]:
        """Yield the real head while the model returns its projection inputs for chunked CE."""
        head = _output_head(model)
        path = next(name for name, module in model.named_modules() if module is head)
        parent_path, _, name = path.rpartition(".")
        parent = model.get_submodule(parent_path)
        # Shadow the attribute without changing its FSDP module registration.
        object.__setattr__(parent, name, nn.Identity())
        try:
            yield head
        finally:
            object.__delattr__(parent, name)

    def forward(
        self, input: torch.Tensor, *, detach_weight: bool = False
    ) -> torch.Tensor:
        if detach_weight:
            return F.linear(
                input, self.weight.detach(), self.bias.detach() if self.bias is not None else None
            )
        return super().forward(input)


def project_draft_logits(
    head: nn.Module, hidden_states: torch.Tensor, *, detach: bool = False
) -> torch.Tensor:
    """Project MTP draft hidden states, detaching head weights when requested."""
    if not detach or isinstance(head, nn.Identity):
        return head(hidden_states)
    if not isinstance(head, DetachedHeadMixin):
        raise RuntimeError(
            "mtp_detach_heads=True requires a prepared output head. "
            f"Use LMHead.prepare(model) or LMHeadLoRA. Got {type(head).__name__}."
        )
    return head(hidden_states, detach_weight=True)
