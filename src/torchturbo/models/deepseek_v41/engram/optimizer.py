"""Row-sparse optimization of DSV4.1 owner-local Host Engram tables."""

from collections import defaultdict
from collections.abc import Callable
import json
import os
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ....engine.checkpoint.distributed import collective_check, rank_zero_call
from ....engine.checkpoint.layout import save_json, sync_directory
from .host_embedding import (
    TrainableHostEmbedding,
    _exchange_owner_rows,
    merge_row_gradients,
)


_BLOCK_ROWS = 4096


class _PreparedRowStep(NamedTuple):
    slots: dict[int, int]
    moments: list[tuple[torch.Tensor, torch.Tensor]]
    batches: dict[int, torch.Tensor]


def _validate_rows(rows: torch.Tensor, values: torch.Tensor, num_rows: int, width: int) -> None:
    if rows.device.type != "cpu" or rows.dtype != torch.long or rows.ndim != 1:
        raise ValueError("Invalid Host Engram gradient row layout.")
    if values.device.type != "cpu" or values.dtype != torch.float32 or values.shape != (rows.numel(), width):
        raise ValueError("Invalid Host Engram gradient value layout.")
    if ((rows < 0) | (rows >= num_rows)).any():
        raise ValueError("Invalid Host Engram gradient row IDs.")


class ActiveRowAdam:
    """Store FP32 moments in blocks allocated only when a row is visited."""

    def __init__(self) -> None:
        self.step_count = 0
        self.slots: dict[int, int] = {}
        self.moments: list[tuple[torch.Tensor, torch.Tensor]] = []

    @staticmethod
    def _allocate_block(width: int) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (_BLOCK_ROWS, width)
        return (
            torch.zeros(shape, dtype=torch.float32, device="cpu"),
            torch.zeros(shape, dtype=torch.float32, device="cpu"),
        )

    def prepare_step(
        self, rows: torch.Tensor, values: torch.Tensor, num_rows: int, width: int,
    ) -> _PreparedRowStep:
        _validate_rows(rows, values, num_rows, width)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Non-finite Host Engram gradients.")
        new_slots = {}
        used_slots = set()
        batches: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for index, row in enumerate(rows.tolist()):
            slot = self.slots.get(row)
            if slot is None:
                slot = new_slots.setdefault(row, len(self.slots) + len(new_slots))
            elif not 0 <= slot < len(self.slots) or slot // _BLOCK_ROWS >= len(self.moments):
                raise ValueError("Invalid Host Engram optimizer slot.")
            if slot in used_slots:
                raise ValueError("Duplicate Host Engram optimizer slot in row gradients.")
            used_slots.add(slot)
            block, offset = divmod(slot, _BLOCK_ROWS)
            batches[block].append((index, offset))
        needed_blocks = (len(self.slots) + len(new_slots) + _BLOCK_ROWS - 1) // _BLOCK_ROWS
        new_moments = [self._allocate_block(width) for _ in range(len(self.moments), needed_blocks)]
        packed = {block: torch.tensor(batch, dtype=torch.long, device="cpu") for block, batch in batches.items()}
        return _PreparedRowStep(new_slots, new_moments, packed)

    @torch.no_grad()
    def _apply_step(
        self, weight: torch.Tensor, rows: torch.Tensor, values: torch.Tensor, prepared: _PreparedRowStep,
        *, lr: float, betas: tuple[float, float], eps: float,
    ) -> None:
        self.slots.update(prepared.slots)
        self.moments.extend(prepared.moments)
        self.step_count += 1
        beta1, beta2 = betas
        step_size = lr * (1 - beta2 ** self.step_count) ** 0.5 / (1 - beta1 ** self.step_count)
        for block, batch in prepared.batches.items():
            indices, offsets = batch.T
            selected_rows = rows[indices]
            gradient = values[indices]
            first, second = self.moments[block]
            mean = first[offsets].mul_(beta1).add_(gradient, alpha=1 - beta1)
            variance = second[offsets].mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
            first.index_copy_(0, offsets, mean)
            second.index_copy_(0, offsets, variance)
            updated = weight[selected_rows].float().addcdiv_(mean, variance.sqrt().add_(eps), value=-step_size)
            weight.index_copy_(0, selected_rows, updated.to(weight.dtype))

    def step(
        self, weight: torch.Tensor, rows: torch.Tensor, values: torch.Tensor,
        *, lr: float, betas: tuple[float, float], eps: float,
    ) -> None:
        prepared = self.prepare_step(rows, values, *weight.shape)
        self._apply_step(weight, rows, values, prepared, lr=lr, betas=betas, eps=eps)

    def state_dict(self, width: int) -> dict:
        num_rows = len(self.slots)
        # Do not serialize the unused tail of the last allocation block.
        moments = tuple(
            torch.cat([block[i] for block in self.moments])[:num_rows].clone()
            if self.moments else torch.empty((0, width), dtype=torch.float32, device="cpu")
            for i in range(2)
        )
        return {"step": self.step_count, "rows": torch.tensor(list(self.slots), dtype=torch.long, device="cpu"),
                "exp_avg": moments[0], "exp_avg_sq": moments[1]}

    @classmethod
    def from_state_dict(cls, saved: dict, num_rows: int, width: int) -> "ActiveRowAdam":
        rows, first, second = (saved[key] for key in ("rows", "exp_avg", "exp_avg_sq"))
        step = saved["step"]
        if type(step) is not int or step < 0 or (step == 0 and rows.numel()):
            raise ValueError("Invalid Host Engram optimizer step count.")
        if rows.ndim != 1 or rows.dtype != torch.long:
            raise ValueError("Invalid Host Engram optimizer row layout.")
        if rows.numel() != rows.unique().numel() or ((rows < 0) | (rows >= num_rows)).any():
            raise ValueError("Invalid Host Engram optimizer row IDs.")
        expected_shape = (rows.numel(), width)
        if any(tensor.shape != expected_shape or tensor.dtype != torch.float32 for tensor in (first, second)):
            raise ValueError("Invalid Host Engram optimizer moment layout.")
        state = cls()
        state.step_count = step
        state.slots = {row: index for index, row in enumerate(rows.tolist())}
        for start in range(0, rows.numel(), _BLOCK_ROWS):
            state.moments.append(state._allocate_block(width))
            count = min(_BLOCK_ROWS, rows.numel() - start)
            for target, values in zip(state.moments[-1], (first, second), strict=True):
                target[:count].copy_(values[start:start + count])
        return state


class HostEngramOptimizer:
    """Synchronize per-row gradients and track owner-local sparse state."""

    def __init__(
        self, tables: dict[str, TrainableHostEmbedding],
        replica_group: ProcessGroup | None, device: torch.device,
    ) -> None:
        if not tables:
            raise ValueError("Host Engram optimizer requires at least one table.")
        self.tables = dict(sorted(tables.items()))
        self.replica_group = replica_group
        self.replica_size = 1 if replica_group is None else dist.get_world_size(replica_group)
        self.device = device
        first = next(iter(self.tables.values()))
        self.ep_group = first.ep_group
        self.ep_rank = first.ep_rank
        if any(table.ep_group is not self.ep_group for table in self.tables.values()):
            raise ValueError("Host Engram optimizer tables must share the same EP group.")
        self.states = {name: ActiveRowAdam() for name in self.tables}
        self.gradients: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        self.active_tables: set[str] = set()
        self.clipped = False
        self.update_failed = False

    def require_usable(self) -> None:
        if self.update_failed:
            raise RuntimeError("Host Engram update failed after writes began. Restart from a complete checkpoint.")

    def _owner_rows(self, table: TrainableHostEmbedding) -> tuple[torch.Tensor, torch.Tensor]:
        rows = torch.empty(0, dtype=torch.long, device=self.device)
        values = torch.empty((0, table.weight.size(1)), dtype=torch.float32, device=self.device)
        if table.weight.requires_grad and table.pending_gradients:
            pending_rows, pending_values = zip(*table.pending_gradients, strict=True)
            rows, values = merge_row_gradients(torch.cat(pending_rows), torch.cat(pending_values))
            rows, values = rows.to(self.device), values.to(self.device)
        if table.ep_size > 1:
            owner_rows, sends, receives = _exchange_owner_rows(rows, table.weight.size(0), table.ep_group)
            owner_values = values.new_empty((sum(receives), values.size(1)))
            dist.all_to_all_single(owner_values, values, receives, sends, group=table.ep_group)
            rows, values = merge_row_gradients(owner_rows, owner_values)
        return rows - table.ep_rank * table.weight.size(0), values

    def _merge_replicas(self, rows: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.replica_size == 1:
            return rows.cpu(), values.cpu()
        count = rows.new_tensor([rows.numel()])
        counts = [torch.empty_like(count) for _ in range(self.replica_size)]
        dist.all_gather(counts, count, group=self.replica_group)
        lengths = [part.item() for part in counts]
        width = max(lengths)
        if not width:
            return rows.cpu(), values.cpu()
        padded_rows = torch.nn.functional.pad(rows, (0, width - rows.numel()))
        padded_values = torch.nn.functional.pad(values, (0, 0, 0, width - rows.numel()))
        replica_rows = [torch.empty_like(padded_rows) for _ in lengths]
        replica_values = [torch.empty_like(padded_values) for _ in lengths]
        dist.all_gather(replica_rows, padded_rows, group=self.replica_group)
        dist.all_gather(replica_values, padded_values, group=self.replica_group)
        return merge_row_gradients(
            torch.cat([part[:length].cpu() for part, length in zip(replica_rows, lengths, strict=True)]),
            torch.cat([part[:length].cpu() for part, length in zip(replica_values, lengths, strict=True)]),
        )

    def synchronize(self) -> None:
        """Close the accumulation window, including empty contributions from all ranks."""
        if self.gradients is not None:
            return
        def validate_pending():
            for table in self.tables.values():
                if table.weight.requires_grad:
                    for rows, values in table.pending_gradients:
                        _validate_rows(rows, values, table.num_embeddings, table.weight.size(1))

        # Validate local rows before any rank enters EP all-to-all.
        collective_check(validate_pending)
        gradients = {}
        active = []
        for name, table in self.tables.items():
            gradients[name] = self._merge_replicas(*self._owner_rows(table))
            rows, values = gradients[name]
            values.div_(table.ep_size * self.replica_size)
            active.append(rows.numel() > 0)
        flags = torch.tensor(active, dtype=torch.int32, device=self.device)
        if self.ep_group is not None and dist.get_world_size(self.ep_group) > 1:
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.ep_group)
        self.active_tables = {name for name, flag in zip(self.tables, flags.tolist(), strict=True) if flag}
        self.gradients = gradients
        for table in self.tables.values():
            table.pending_gradients.clear()
            table.gradients_closed = True

    def grad_norm(self) -> torch.Tensor:
        """Return the L2 norm after averaging, counting each owner once."""
        if self.gradients is None:
            raise RuntimeError("Synchronize Host Engram gradients before computing their norm.")
        values = [values for _, values in self.gradients.values() if values.numel()]
        local_max = torch.zeros((), device="cpu")
        if values:
            local_max = torch.stack([value.abs().max() for value in values]).amax()
        scale = local_max.to(self.device).nan_to_num(nan=float("inf"), posinf=float("inf"))
        distributed = self.ep_group is not None and dist.get_world_size(self.ep_group) > 1
        if distributed:
            dist.all_reduce(scale, op=dist.ReduceOp.MAX, group=self.ep_group)
        if not torch.isfinite(scale) or scale == 0:
            return scale
        magnitude = scale.cpu()
        squared = torch.zeros((), device="cpu")
        for value in values:
            squared += (value / magnitude).square().sum()
        squared = squared.to(self.device)
        if distributed:
            dist.all_reduce(squared, group=self.ep_group)
        return squared.sqrt() * scale

    def scale_gradients(self, coefficient: float) -> None:
        if self.gradients is None:
            raise RuntimeError("Synchronize Host Engram gradients before scaling them.")
        for _, values in self.gradients.values():
            values.mul_(coefficient)
        self.clipped = True

    def zero_grad(self) -> None:
        """Discard accumulated and reduced rows, including after a skipped step."""
        for table in self.tables.values():
            table.pending_gradients.clear()
            table.gradients_closed = False
        self.gradients = None
        self.active_tables.clear()
        self.clipped = False

    def require_clean(self) -> None:
        if self.gradients is not None or any(table.pending_gradients for table in self.tables.values()):
            raise RuntimeError("Call optimizer.zero_grad(set_to_none=True) to clear Host Engram gradients first.")

    def prepare_step(self) -> dict[str, _PreparedRowStep]:
        def prepare():
            if self.gradients is None:
                raise RuntimeError("Synchronize Host Engram gradients before stepping.")
            return {
                name: self.states[name].prepare_step(
                    *self.gradients[name], self._logical_local_rows(table), table.weight.size(1),
                )
                for name, table in self.tables.items() if name in self.active_tables and table.weight.requires_grad
            }

        return collective_check(prepare)

    def apply_step(
        self, prepared: dict[str, _PreparedRowStep], *, lr: float, betas: tuple[float, float], eps: float,
    ) -> None:
        assert self.gradients is not None
        for name, row_step in prepared.items():
            self.states[name]._apply_step(
                self.tables[name].weight, *self.gradients[name], row_step, lr=lr, betas=betas, eps=eps,
            )

    def step(self, *, lr: float, betas: tuple[float, float], eps: float) -> None:
        if not torch.isfinite(self.grad_norm()):
            raise FloatingPointError("Non-finite Host Engram gradient norm.")
        prepared = self.prepare_step()
        collective_check(lambda: self.apply_step(prepared, lr=lr, betas=betas, eps=eps))
        self.zero_grad()

    def _geometry(self) -> dict:
        return {
            name: (table.num_embeddings, table.ep_size, table.ep_rank, tuple(table.weight.shape),
                   table.hash_fingerprint)
            for name, table in self.tables.items()
        }

    def _logical_local_rows(self, table: TrainableHostEmbedding) -> int:
        local_rows = table.weight.size(0)
        return max(0, min(local_rows, table.num_embeddings - table.ep_rank * local_rows))

    def save(self, directory: Path) -> None:
        """Save compact row moments once per owner without serializing pending gradients."""
        def initialize() -> str:
            name = uuid4().hex
            (directory / name).mkdir(parents=True)
            return name

        generation = directory / rank_zero_call(initialize)

        def write() -> None:
            self.require_clean()
            if self.replica_group is not None and dist.get_rank(self.replica_group) != 0:
                return
            payload = {
                "version": 1,
                "geometry": self._geometry(),
                "states": {name: self.states[name].state_dict(table.weight.size(1))
                           for name, table in self.tables.items()},
            }
            with (generation / f"engram_optimizer_ep{self.ep_rank}.pt").open("xb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())

        def publish() -> None:
            sync_directory(generation)
            staged = directory / f"{generation.name}.json"
            save_json({"generation": generation.name}, str(staged))
            staged.replace(directory / "state.json")
            sync_directory(directory)

        collective_check(write)
        rank_zero_call(publish)

    def read_checkpoint(self, directory: Path) -> dict[str, ActiveRowAdam]:
        """Read and validate all owners' state before changing the optimizer."""
        metadata = rank_zero_call(lambda: json.loads((directory / "state.json").read_text()))
        generation = directory / metadata["generation"]

        def read() -> dict[str, ActiveRowAdam]:
            path = generation / f"engram_optimizer_ep{self.ep_rank}.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["version"] != 1 or saved["geometry"] != self._geometry():
                raise ValueError("Host Engram optimizer checkpoint geometry or hash fingerprint differs.")
            if set(saved["states"]) != set(self.tables):
                raise ValueError("Host Engram optimizer checkpoint table names differ.")
            return {
                name: ActiveRowAdam.from_state_dict(
                    saved["states"][name], self._logical_local_rows(table), table.weight.size(1),
                )
                for name, table in self.tables.items()
            }

        return collective_check(read)


class HostEngramAdamW(torch.optim.Optimizer):
    """Expose a single optimizer step for dense AdamW and row-sparse Engram."""

    def __init__(
        self, dense_optimizer: torch.optim.Optimizer, sparse_optimizer: HostEngramOptimizer,
        validate_gradients: Callable[[], torch.Tensor],
    ) -> None:
        if not isinstance(dense_optimizer, torch.optim.AdamW):
            raise ValueError("Trainable Host Engram requires AdamW.")
        if any(
            group["amsgrad"] or group["maximize"] or group["differentiable"]
            for group in dense_optimizer.param_groups
        ):
            raise ValueError("Trainable Host Engram requires standard minimizing AdamW updates.")
        self.dense_optimizer = dense_optimizer
        self.sparse_optimizer = sparse_optimizer
        self.validate_gradients = validate_gradients
        self._restoring_sparse_state: dict[str, ActiveRowAdam] | None = None
        super().__init__(dense_optimizer.param_groups, dense_optimizer.defaults)
        self.refresh_param_groups()

    def refresh_param_groups(self) -> None:
        self.param_groups = self.dense_optimizer.param_groups
        self.state = self.dense_optimizer.state
        if self._restoring_sparse_state is not None:
            self.sparse_optimizer.states = self._restoring_sparse_state
            self.sparse_optimizer.zero_grad()
            self._restoring_sparse_state = None

    def load_state_dict(self, state_dict: dict) -> None:
        self._restoring_sparse_state = None
        self.dense_optimizer.load_state_dict(state_dict)
        self.refresh_param_groups()

    def save_external_state(self, directory: Path) -> None:
        self.sparse_optimizer.require_usable()
        self.sparse_optimizer.save(directory)

    def load_external_state(self, directory: Path) -> None:
        # DCP refreshes the wrapper after the dense state has been restored.
        self._restoring_sparse_state = None
        self._restoring_sparse_state = self.sparse_optimizer.read_checkpoint(directory)

    def step(self, closure: Callable[[], float] | None = None) -> None:
        self.sparse_optimizer.require_usable()
        self._restoring_sparse_state = None

        def step_options():
            if closure is not None:
                raise ValueError("Trainable Host Engram does not support optimizer closures.")
            group = self.param_groups[0]
            keys = ("lr", "betas", "eps")
            if any(option[key] != group[key] for option in self.param_groups[1:] for key in keys):
                raise ValueError("Trainable Host Engram requires a shared LR, betas and eps.")
            return {key: group[key] for key in keys}

        try:
            options = collective_check(step_options)
            if not self.sparse_optimizer.clipped:
                self.validate_gradients()
            prepared = self.sparse_optimizer.prepare_step()
        except Exception:
            self.zero_grad(set_to_none=True)
            raise

        try:
            # Do not begin sparse writes until all ranks have finished dense AdamW.
            # A failure inside AdamW communication still requires whole-job teardown.
            collective_check(self.dense_optimizer.step)
            collective_check(lambda: self.sparse_optimizer.apply_step(prepared, **options))
        except Exception as error:
            self.sparse_optimizer.update_failed = True
            raise RuntimeError(
                "Host Engram joint update failed after writes began. Restart from a complete checkpoint."
            ) from error
        self.sparse_optimizer.zero_grad()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._restoring_sparse_state = None
        try:
            self.dense_optimizer.zero_grad(set_to_none=set_to_none)
        finally:
            self.sparse_optimizer.zero_grad()
