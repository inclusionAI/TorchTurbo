"""Per-layer routing replay for a single local microbatch."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


def valid_replay_rows(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Return a mask of rows containing distinct, in-range expert IDs."""
    valid = ((ids >= 0) & (ids < num_experts)).all(dim=-1)
    if ids.size(-1) > 1:
        ordered = ids.sort(dim=-1).values
        valid &= (ordered[..., 1:] != ordered[..., :-1]).all(dim=-1)
    return valid


@dataclass(frozen=True)
class RouterReplay:
    """Validated [tokens, topk] IDs and the local rows that need dynamic routing."""

    topk_indices: torch.Tensor
    missing_rows: torch.Tensor

    @classmethod
    def from_ids(cls, ids: torch.Tensor, num_experts: int) -> RouterReplay:
        """Validate standalone inputs when no engine batch validation is available."""
        if ids.ndim != 2:
            raise ValueError("Expected replay IDs of shape [tokens, topk]")
        if ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
            raise ValueError("Expected integer replay IDs")
        ids = ids.long()
        missing = (ids == -1).all(dim=-1)
        if not (valid_replay_rows(ids, num_experts) | missing).all():
            raise ValueError("Expected distinct in-range expert IDs or an all -1 row")
        return cls(ids, missing.nonzero(as_tuple=True)[0])

    def get_replay_topk(
        self,
        scores: torch.Tensor,
        topk: int,
        dynamic_topk: Callable[[torch.Tensor | None], tuple[torch.Tensor | None, torch.Tensor]],
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Use recorded choices, computing dynamic choices only for missing rows."""
        expected = (scores.size(0), topk)
        if self.topk_indices.shape != expected:
            raise ValueError(
                f"Expected replay IDs of shape {expected}, got {tuple(self.topk_indices.shape)}"
            )
        count = self.missing_rows.numel()
        if count and count == scores.size(0):
            return dynamic_topk(None)

        indices = self.topk_indices.to(device=scores.device, dtype=torch.long)
        if count:
            rows = self.missing_rows.to(scores.device)
            _, fallback = dynamic_topk(rows)
            # The original view is shared with the engine and checkpoint snapshots.
            indices = indices.index_copy(0, rows, fallback)
        return None, indices
