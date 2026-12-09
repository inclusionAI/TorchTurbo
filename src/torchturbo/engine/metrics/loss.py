"""Step-level LM loss statistics grouped by dataset source."""

from __future__ import annotations

import torch
import torch.distributed as dist


class LossMetricTracker:
    """Accumulate CE sums and pack means without retaining autograd graphs."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        # Empty ranks must allocate on the same device as ranks with records.
        self.device = torch.device(device)
        self.groups: tuple[str, ...] = ()
        self._totals: torch.Tensor | None = None
        self._counts: torch.Tensor | None = None

    def set_groups(self, groups: tuple[str, ...]) -> None:
        """Set the same ordered source names on every training rank."""
        if len(set(groups)) != len(groups) or any(not name for name in groups):
            raise ValueError("Loss metric groups must have unique nonempty names")
        self.groups = tuple(groups)
        self.clear()

    def clear(self) -> None:
        """Discard pending microbatches, including an interrupted partial step."""
        self._totals = None
        self._counts = None

    @torch.no_grad()
    def record(self, group: str, stats: torch.Tensor, *, sp_rank: int) -> None:
        """Record a full pack's detached CE sum and supervised token count."""
        index = self.groups.index(group)
        if self._totals is None:
            self._totals = stats.new_zeros((len(self.groups), 2), dtype=torch.float32)
            self._counts = stats.new_zeros((len(self.groups), 2), dtype=torch.int64)
        # Every SP rank sees the full-pack stats; contribute only one copy.
        if sp_rank != 0:
            return
        loss_sum, num_tokens = stats.detach().unbind()
        self._totals[index, 0].add_(loss_sum)
        self._totals[index, 1].add_(loss_sum / num_tokens.clamp(min=1))
        self._counts[index, 0].add_(num_tokens.to(torch.int64))
        # Match the GPU modal_num_ranks predicate for pack-mean reporting.
        self._counts[index, 1].add_(((loss_sum > 0) & (num_tokens > 0)).to(torch.int64))

    @torch.no_grad()
    def finish_step(self) -> dict[str, torch.Tensor]:
        """Reduce one optimizer step; absent sources still join both collectives."""
        if not self.groups:
            return {}
        totals, counts = self._totals, self._counts
        if totals is None:
            totals = torch.zeros(
                (len(self.groups), 2), device=self.device, dtype=torch.float32
            )
            counts = torch.zeros(
                (len(self.groups), 2), device=self.device, dtype=torch.int64
            )
        if dist.is_initialized():
            dist.all_reduce(totals)
            dist.all_reduce(counts)
        self.clear()
        metrics: dict[str, torch.Tensor] = {}
        token_counts = counts[:, 0].tolist()
        total_tokens = sum(token_counts)
        if total_tokens:
            metrics["mtp_loss/main"] = totals[:, 0].sum() / total_tokens
        for index, (name, num_tokens) in enumerate(zip(self.groups, token_counts)):
            if num_tokens == 0:
                continue
            metrics[f"loss_megatron/{name}"] = totals[index, 0] / num_tokens
            metrics[f"loss/{name}"] = totals[index, 1] / counts[index, 1].clamp(min=1)
        return metrics
