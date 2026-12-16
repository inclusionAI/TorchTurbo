"""Packed RL rollout route validation before any model collectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import nn

from ..adapters.rl.packed import get_packed_mb_orig, get_packed_mb_padded
from .config import RoutingReplayMode

if TYPE_CHECKING:
    from ..models.modules.moe.moe_layer import BaseMoELayer


@dataclass(frozen=True)
class ValidatedReplay:
    """One local microbatch with columns indexed by absolute decoder layer."""

    layers: tuple[BaseMoELayer, ...]
    ids: torch.Tensor


def _decoder_layers(model: nn.Module) -> tuple[int, tuple[BaseMoELayer, ...]]:
    from ..models.modules.moe.moe_layer import BaseMoELayer

    modules = [m for m in model.modules() if isinstance(m, BaseMoELayer)]
    if not any(m.replay_layer_index is not None for m in modules):
        raise ValueError("rollout_expert_ids require a model with replayable decoder MoE layers")

    text_config = model.config.get_text_config()
    num_layers = text_config.num_hidden_layers
    mapped = {}
    for layer in modules:
        index = layer.replay_layer_index
        if index is None:
            # Prediction layers follow the decoder and have no rollout column.
            if layer.layer_number is not None and layer.layer_number >= num_layers:
                continue
            raise ValueError(f"Missing replay index for decoder MoE layer {layer.layer_number}")
        if not 0 <= index < num_layers or index in mapped:
            raise ValueError(f"Expected unique replay layer indices in [0, {num_layers}), got {index}")
        if index != layer.layer_number:
            raise ValueError(f"Replay column {index} does not match decoder layer {layer.layer_number}")
        mapped[index] = layer

    # A partial parallel plan can leave a native MoE outside BaseMoELayer.
    model_type = model.config.model_type
    if model_type in ("bailing_hybrid", "bailing_moe_v3_vl", "deepseek_v4"):
        first = 0 if model_type == "deepseek_v4" else text_config.first_k_dense_replace
        expected = set(range(first, num_layers))
        if mapped.keys() != expected:
            raise ValueError(
                f"Replay decoder columns differ from {model_type}: "
                f"missing={sorted(expected - mapped.keys())}, extra={sorted(mapped.keys() - expected)}"
            )
    return num_layers, tuple(mapped.values())


def _local_ids(
    mb: dict[str, Any], sp_size: int, num_layers: int, topk: int,
) -> torch.Tensor:
    tokens = mb["input_ids"]
    ids = mb.get("rollout_expert_ids")
    if ids is None:
        raise ValueError("Missing rollout_expert_ids for enabled routing replay")
    if not isinstance(ids, torch.Tensor) or ids.dtype not in (
        torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64,
    ):
        raise ValueError("rollout_expert_ids must have an integer dtype")

    local_tokens, remainder = divmod(tokens.size(-1), sp_size)
    expected = (local_tokens, num_layers, topk)
    if ids.shape == (local_tokens, num_layers * topk):
        ids = ids.reshape(expected)
    if remainder or ids.shape != expected:
        raise ValueError(
            f"Expected rollout_expert_ids [tokens, layers, topk] {expected}, got {tuple(ids.shape)}"
        )
    return ids.to(device=tokens.device)


def _invalid_tokens(ids: torch.Tensor, layers: tuple[BaseMoELayer, ...]) -> torch.Tensor:
    from ..models.modules.moe.utils import valid_replay_rows

    # Check each group against its own router bounds. Dense slots are unused.
    groups: dict[int, list[int]] = {}
    for layer in layers:
        groups.setdefault(layer.router.config.num_moe_experts, []).append(layer.replay_layer_index)
    valid = torch.ones(ids.size(0), dtype=torch.bool, device=ids.device)
    missing = torch.ones_like(valid)
    for num_experts, indices in groups.items():
        rows = ids[:, indices, :]
        if rows.dtype in (torch.int8, torch.uint8, torch.int16):
            # Compare in a dtype that can represent both -1 and the exclusive bound.
            rows = rows.int()
        valid &= valid_replay_rows(rows, num_experts).all(dim=1)
        missing &= (rows == -1).all(dim=(1, 2))
    return ~(valid | missing)


def validate_replay_batch(
    model: nn.Module,
    mb_list: list[Any],
    mode: RoutingReplayMode,
    sp_size: int,
) -> list[ValidatedReplay | None]:
    """Check all local microbatches and agree on failure across FSDP ranks."""
    enabled = RoutingReplayMode(mode) == RoutingReplayMode.REPLACE
    padded = [get_packed_mb_padded(item) for item in mb_list]
    if not enabled and not any(mb.get("rollout_expert_ids") is not None for mb in padded):
        return [None] * len(padded)

    device = padded[0]["input_ids"].device if padded else next(model.parameters()).device
    routes: list[ValidatedReplay | None] = []
    invalid = []
    error = None
    try:
        num_layers, layers = _decoder_layers(model)
        topk = layers[0].router.config.moe_router_topk
        if any(layer.router.config.moe_router_topk != topk for layer in layers):
            raise ValueError("All replay layers must have the same topk")
        for index, mb in enumerate(padded):
            if not enabled and mb.get("rollout_expert_ids") is None:
                routes.append(None)
                continue
            ids = _local_ids(mb, sp_size, num_layers, topk)
            original = get_packed_mb_orig(mb_list[index]).get("input_ids")
            tokens = mb["input_ids"]
            if (
                not isinstance(original, torch.Tensor)
                or tokens.ndim != 2
                or tokens.size(0) != 1
                or original.numel() + mb.get("_sp_pad_size", 0) != tokens.size(-1)
            ):
                raise ValueError("Packed length must preserve the original token prefix")
            prefix = tokens[0, :original.numel()]
            reordered = (prefix != original.reshape(-1).to(prefix.device)).any()
            invalid.append((index, reordered, _invalid_tokens(ids, layers)))
            routes.append(ValidatedReplay(layers, ids) if enabled else None)
    except ValueError as exc:
        error = f"Routing replay microbatch {len(routes)}: {exc}"

    failed = torch.tensor(int(error is not None), dtype=torch.int32, device=device)
    if invalid:
        flags = torch.stack([reordered | mask.any() for _, reordered, mask in invalid])
        failed = torch.maximum(failed, flags.any().int())
    if enabled and dist.is_initialized() and dist.get_world_size() > 1:
        # FSDP2 spans the training world. DP alone excludes the other SP shards.
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        if error is not None:
            raise ValueError(error)
        for index, reordered, mask in invalid:
            if reordered:
                raise ValueError(f"Changed token prefix in routing replay microbatch {index}")
            if mask.any():
                token = mask.nonzero()[0].item()
                raise ValueError(
                    f"Invalid rollout_expert_ids at microbatch {index}, local token {token}: "
                    "expected distinct in-range IDs or -1 across all routed layers"
                )
        raise ValueError("Routing replay validation failed on another training rank")
    return routes
