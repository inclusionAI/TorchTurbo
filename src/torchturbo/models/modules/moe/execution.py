"""Execution contracts for optional expert-parallel model schedules."""
from __future__ import annotations
from typing import TYPE_CHECKING, Protocol
import torch
if TYPE_CHECKING:
    from .experts import GroupedMLP
    from .token_dispatcher import MoETokenDispatcher

class ExpertExecution(Protocol):
    """Run expert computation while preserving the owning module's hooks."""
    def __call__(self, module: GroupedMLP, tokens: torch.Tensor,
                 counts: torch.Tensor, probs: torch.Tensor) -> tuple[torch.Tensor, None]: ...

class ExpertExecutionFactory(Protocol):
    """Bind a schedule to one invocation's immutable routing metadata."""
    def __call__(self, dispatcher: MoETokenDispatcher, tokens: torch.Tensor) -> ExpertExecution | None: ...
