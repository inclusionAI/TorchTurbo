"""EP owner-local storage and routing for Host Engram embeddings."""

from contextvars import ContextVar
import json
import os
from pathlib import Path
import struct
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed import ProcessGroup
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharded_tensor import Shard, ShardedTensor, init_from_local_shards

from ....engine.checkpoint.distributed import collective_check, rank_zero_call
from ....runtime import TurboDevice, get_device_runtime


_IO_BYTES = 64 * 1024 * 1024
_HASH_METADATA_KEY = "engram_hash_fingerprint"
engine_trainable_host_engram = ContextVar("deepseek_v41_trainable_host_engram", default=False)


def _save_sharded_weight(module, state, prefix, _metadata):
    state[prefix + "weight"] = module.sharded_weight()


def _load_sharded_weight(module, state, prefix, *_args):
    key = prefix + "weight"
    if key not in state:
        return
    weight = state.get(key)
    if not isinstance(weight, ShardedTensor):
        raise ValueError("Frozen Engram DCP requires globally offset CPU shards.")
    shards = weight.local_shards()
    logical_rows = module.num_embeddings - module.ep_rank * module.weight.size(0)
    if logical_rows > 0 and (not shards or shards[0].tensor.data_ptr() != module.weight.data_ptr()):
        raise ValueError("Frozen Engram DCP must restore into the owner-local weight.")
    with torch.no_grad():
        module.weight[max(logical_rows, 0):].zero_()
    state[key] = module.weight.detach()


class FrozenHostEmbedding(nn.Module):
    """Hold only the rank's BF16 interval and expose global offsets to DCP."""

    def __init__(
        self,
        weight: torch.Tensor,
        num_embeddings: int,
        ep_group: ProcessGroup | None,
        hash_fingerprint: str,
        *,
        pin_result: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.num_embeddings = num_embeddings
        self.ep_group = ep_group
        self.ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        self.ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)
        self.hash_fingerprint = hash_fingerprint
        self.pin_result = pin_result
        self.hf_rows_loaded = False
        self.register_state_dict_post_hook(_save_sharded_weight)
        self.register_load_state_dict_pre_hook(_load_sharded_weight)

    def get_extra_state(self) -> tuple[int, int, str]:
        return self.num_embeddings, self.ep_size, self.hash_fingerprint

    def set_extra_state(self, state: tuple[int, int, str]) -> None:
        if state != self.get_extra_state():
            raise ValueError("Frozen Engram DCP layout or tokenizer/hash fingerprint differs.")

    def sharded_weight(self) -> ShardedTensor:
        """Represent the full logical shape without gathering owner-local rows."""
        local_rows, dim = self.weight.shape
        start = self.ep_rank * local_rows
        logical_rows = min(local_rows, self.num_embeddings - start)
        shards = []
        if logical_rows > 0:
            shards.append(Shard(
                self.weight.detach()[:logical_rows],
                ShardMetadata([start, 0], [logical_rows, dim], f"rank:{dist.get_rank()}/cpu"),
            ))
        return init_from_local_shards(
            shards, self.num_embeddings, dim, process_group=self.ep_group,
        )

    def load_hf_rows(self, path: Path, key: str) -> None:
        """Read only this owner's rows from the checkpoint tensor."""
        from safetensors import SafetensorError
        from safetensors.torch import safe_open

        local_rows, dim = self.weight.shape
        start = self.ep_rank * local_rows
        stop = min(start + local_rows, self.num_embeddings)
        chunk_rows = max(1, _IO_BYTES // (dim * self.weight.element_size()))
        try:
            with torch.no_grad(), safe_open(path, framework="pt", device="cpu") as source:
                # Legacy HF sources supply the tokenizer/config but carry no table metadata.
                fingerprint = (source.metadata() or {}).get(_HASH_METADATA_KEY, self.hash_fingerprint)
                if fingerprint != self.hash_fingerprint:
                    raise ValueError(f"Frozen Engram {key} HF fingerprint differs.")
                sliced = source.get_slice(key)
                if sliced.get_shape() != [self.num_embeddings, dim] or sliced.get_dtype() != "BF16":
                    raise ValueError(f"Frozen Engram {key} requires its original logical shape and BF16 dtype.")
                for left in range(start, stop, chunk_rows):
                    end = min(left + chunk_rows, stop)
                    self.weight[left - start:end - start].copy_(sliced[left:end])
                self.weight[max(stop - start, 0):].zero_()
        except SafetensorError as exc:
            # The HF loader propagates rank-local failures with all_gather_object.
            raise ValueError(f"Cannot read Frozen Engram {key} from {path}: {exc}") from exc
        self.hf_rows_loaded = True

    def save_hf_rows(self, path: Path, key: str) -> None:
        """Stream disjoint owner ranges to a single logical safetensors tensor."""
        local_rows, dim = self.weight.shape
        row_bytes = dim * self.weight.element_size()
        file_size = self.num_embeddings * row_bytes
        header = json.dumps({
            "__metadata__": {"format": "pt", _HASH_METADATA_KEY: self.hash_fingerprint},
            key: {"dtype": "BF16", "shape": [self.num_embeddings, dim], "data_offsets": [0, file_size]},
        }).encode()
        header += b" " * (-len(header) % 8)
        payload_offset = 8 + len(header)

        def initialize() -> None:
            with path.open("xb") as file:
                file.write(struct.pack("<Q", len(header)))
                file.write(header)
                file.truncate(payload_offset + file_size)

        if dist.is_initialized():
            rank_zero_call(initialize)
        else:
            initialize()

        def write_rows() -> None:
            if self.ep_group is not None:
                if 0 not in dist.get_process_group_ranks(self.ep_group):
                    return
            elif dist.is_initialized() and dist.get_rank() != 0:
                return
            start = self.ep_rank * local_rows
            count = min(local_rows, self.num_embeddings - start)
            chunk_rows = max(1, _IO_BYTES // row_bytes)
            with path.open("r+b") as file:
                file.seek(payload_offset + start * row_bytes)
                for left in range(0, count, chunk_rows):
                    value = self.weight[left:min(left + chunk_rows, count)].detach().contiguous()
                    file.write(value.view(torch.uint8).numpy().tobytes())
                file.flush()
                os.fsync(file.fileno())

        collective_check(write_rows)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return lookup_host_rows(
            self.weight, indices, self.num_embeddings, self.ep_group, pin_result=self.pin_result,
        )


def replace_host_embedding(
    embedding: nn.Embedding, *, ep_info: dict[str, Any], **kwargs: Any,
) -> FrozenHostEmbedding:
    """Construct the owner-local parameter before FSDP captures parameter identities."""
    group, ep_size = ep_info["ep_group"], ep_info["ep_size"]
    rows = (embedding.num_embeddings + ep_size - 1) // ep_size
    weight = collective_check(
        lambda: torch.empty(rows, embedding.embedding_dim, device="cpu", dtype=torch.bfloat16)
    )
    pin_result = get_device_runtime().turbo_device is TurboDevice.NPU
    if embedding.weight.requires_grad:
        return TrainableHostEmbedding(
            weight, embedding.num_embeddings, group, "", requires_grad=True, pin_result=pin_result,
        )
    return FrozenHostEmbedding(weight, embedding.num_embeddings, group, "", pin_result=pin_result)


def _exchange_owner_rows(
    sorted_rows: torch.Tensor, local_rows: int, ep_group: ProcessGroup,
) -> tuple[torch.Tensor, list[int], list[int]]:
    """Exchange global row IDs, already grouped by contiguous EP owner."""
    owners = sorted_rows.div(local_rows, rounding_mode="floor")
    send_counts = torch.bincount(owners, minlength=dist.get_world_size(ep_group))
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=ep_group)
    sends, receives = send_counts.tolist(), recv_counts.tolist()
    requested = sorted_rows.new_empty(sum(receives))
    dist.all_to_all_single(requested, sorted_rows, receives, sends, group=ep_group)
    return requested, sends, receives


def lookup_host_rows(
    weight: torch.Tensor,
    indices: torch.Tensor,
    num_embeddings: int,
    ep_group: ProcessGroup | None,
    *,
    pin_result: bool = False,
) -> torch.Tensor:
    """Fetch unique rows from contiguous CPU shards, then restore lookup order.

    Every owner has ceil(num_embeddings / ep_size) physical rows. The last
    owner's tail is outside the logical vocabulary and cannot be requested.
    """
    ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
    ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)
    local_rows = (num_embeddings + ep_size - 1) // ep_size
    flat = indices.reshape(-1)
    invalid_storage = (
        weight.device.type != "cpu" or weight.dtype != torch.bfloat16
        or weight.ndim != 2 or weight.size(0) != local_rows
    )
    invalid = torch.stack((
        ((flat < 0) | (flat >= num_embeddings)).any().to(dtype=torch.int32),
        flat.new_tensor(invalid_storage, dtype=torch.int32),
    ))
    if ep_size > 1:
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=ep_group)
    invalid_ids, invalid_weight = invalid.tolist()
    if invalid_ids:
        raise IndexError(f"Engram row IDs must be in [0, {num_embeddings}).")
    if invalid_weight:
        raise ValueError("Host Engram requires BF16 owner-local CPU storage.")
    unique, inverse = torch.unique(flat, sorted=True, return_inverse=True)
    requested = unique
    if ep_size > 1:
        requested, sends, receives = _exchange_owner_rows(unique, local_rows, ep_group)

    owner_indices = (requested - ep_rank * local_rows).to(device="cpu", dtype=torch.long)
    host_weight = weight.detach()
    if pin_result:
        values = torch.empty(owner_indices.size(0), weight.size(1), dtype=weight.dtype, pin_memory=True)
        torch.index_select(host_weight, 0, owner_indices, out=values)
    else:
        values = host_weight.index_select(0, owner_indices)
    fetched = values.to(device=indices.device, non_blocking=pin_result)
    if ep_size > 1:
        ordered = fetched.new_empty(unique.numel(), weight.size(1))
        dist.all_to_all_single(ordered, fetched, sends, receives, group=ep_group)
        fetched = ordered
    return fetched[inverse].reshape(*indices.shape, weight.size(1))


def merge_row_gradients(
    row_ids: torch.Tensor, gradients: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not row_ids.numel():
        return row_ids, gradients
    rows, inverse = torch.unique(row_ids, sorted=True, return_inverse=True)
    merged = gradients.new_zeros((rows.numel(), gradients.size(1)))
    return rows, merged.index_add_(0, inverse, gradients)


class _TrainableHostLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices, table):
        ctx.save_for_backward(indices)
        ctx.table = table
        return lookup_host_rows(
            weight, indices, table.num_embeddings, table.ep_group, pin_result=table.pin_result,
        )

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        table = ctx.table
        if table.gradients_closed:
            raise RuntimeError("Clear the Host Engram gradients before starting another backward window.")
        if indices.numel():
            rows, values = merge_row_gradients(
                indices.flatten(), grad_output.detach().reshape(-1, table.weight.size(1)).float(),
            )
            table.pending_gradients.append((rows.cpu(), values.cpu()))
        return None, None, None


class TrainableHostEmbedding(FrozenHostEmbedding):
    """Reuse the frozen table layout and accumulate FP32 gradients by visited row."""

    def __init__(
        self, weight: torch.Tensor, num_embeddings: int, ep_group: ProcessGroup | None,
        hash_fingerprint: str, *, requires_grad: bool, pin_result: bool = False,
    ) -> None:
        super().__init__(weight, num_embeddings, ep_group, hash_fingerprint, pin_result=pin_result)
        self.weight.requires_grad_(requires_grad)
        self.pending_gradients: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.gradients_closed = False

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and self.weight.requires_grad:
            return _TrainableHostLookup.apply(self.weight, indices, self)
        return super().forward(indices)
