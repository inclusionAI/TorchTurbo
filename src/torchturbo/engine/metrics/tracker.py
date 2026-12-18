from collections.abc import Callable

import torch
import torch.distributed as dist


class MetricTracker:
    """Average logged metrics and reduce per-source losses at optimizer steps."""

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.totals: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        self._reduced_names: set[str] = set()
        self._device = device
        self.loss_groups: tuple[str, ...] = ()
        self._loss_stats: tuple[torch.Tensor, torch.Tensor] | None = None

    def set_loss_groups(self, groups: tuple[str, ...]) -> None:
        """Enable loss breakdowns for a mix of at least two declared sources."""
        if len(set(groups)) != len(groups) or any(not name for name in groups):
            raise ValueError("Loss metric groups must have unique nonempty names")
        # A new dataset must not inherit the previous mix's unreported losses.
        for name in self._reduced_names:
            del self.totals[name], self.counts[name]
        self._reduced_names.clear()
        self.loss_groups = tuple(groups) if len(groups) > 1 else ()
        self._loss_stats = None
        if self.loss_groups:
            # Even ranks without a local pack must join both step reductions.
            shape = (len(self.loss_groups), 2)
            self._loss_stats = (
                torch.zeros(shape, device=self._device, dtype=torch.float32),
                torch.zeros(shape, device=self._device, dtype=torch.int64),
            )

    @torch.no_grad()
    def record_loss(self, group: str, stats: torch.Tensor, *, sp_rank: int) -> None:
        """Accumulate the CE sum and supervised token count of one full pack."""
        # The backend has already summed the pack across SP replicas.
        if self._loss_stats is None or sp_rank != 0:
            return
        index = self.loss_groups.index(group)
        totals, counts = self._loss_stats
        loss_sum, num_tokens = stats.unbind()
        totals[index, 0].add_(loss_sum)
        counts[index, 0].add_(num_tokens.to(torch.int64))
        totals[index, 1].add_(loss_sum / num_tokens.clamp(min=1))
        # Only packs with positive loss and valid targets count toward the pack mean.
        counts[index, 1].add_(((loss_sum > 0) & (num_tokens > 0)).to(torch.int64))

    @torch.no_grad()
    def finish_step(self) -> None:
        """Reduce all accumulated packs before averaging completed steps."""
        if self._loss_stats is None:
            return
        totals, counts = self._loss_stats
        if dist.is_initialized():
            dist.all_reduce(totals)
            dist.all_reduce(counts)

        metrics: dict[str, torch.Tensor] = {}
        token_counts = counts[:, 0].tolist()
        total_tokens = sum(token_counts)
        if total_tokens:
            metrics["mtp_loss/main"] = totals[:, 0].sum() / total_tokens
        for index, (name, num_tokens) in enumerate(zip(self.loss_groups, token_counts)):
            if num_tokens:
                metrics[f"loss_token_mean/{name}"] = totals[index, 0] / num_tokens
                metrics[f"loss_pack_mean/{name}"] = totals[index, 1] / counts[index, 1].clamp(min=1)
        self.record(metrics)
        self._reduced_names.update(metrics)
        totals.zero_()
        counts.zero_()

    def record(self, metrics: dict[str, torch.Tensor]) -> None:
        for name, value in metrics.items():
            if name not in self.totals:
                self.totals[name] = torch.zeros(
                    (), device=value.device, dtype=torch.float32
                )
                self.counts[name] = 0
            self.totals[name].add_(value.detach().float())
            self.counts[name] += 1

    def collect(self, model: torch.nn.Module) -> None:
        for module in model.modules():
            pop_metrics = getattr(module, "pop_metrics", None)
            if pop_metrics is None:
                continue
            metrics = pop_metrics()
            self.record(metrics)

    def report(
        self,
        logs: dict,
        gather: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        for name, total in self.totals.items():
            count = self.counts[name]
            if count == 0:
                continue
            if name in self._reduced_names:
                logs[name] = round(total.item() / count, 8)
            else:
                total_count = gather(total.new_tensor(count)).sum().item()
                logs[name] = round(gather(total).sum().item() / total_count, 8)
        self._clear_window()

    def clear(self) -> None:
        """Discard the logging window and any unfinished optimizer step."""
        self._clear_window()
        if self._loss_stats is not None:
            for buffer in self._loss_stats:
                buffer.zero_()

    def _clear_window(self) -> None:
        self._reduced_names.clear()
        for total in self.totals.values():
            total.zero_()
        for name in self.counts:
            self.counts[name] = 0
