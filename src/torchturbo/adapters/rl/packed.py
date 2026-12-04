"""Packed-token helpers for RL-style TorchTurbo training."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.nn as dist_nn
import torch.nn.functional as F

from torchturbo.models.modules.attention.ulysses import slice_input_tensor
from torchturbo.ops import ops


def shifted_packed_tensor(
    tensor_full: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    remove_start: int = 0,
    remove_end: int = 1,
) -> torch.Tensor:
    """Remove tokens from the start/end of each sequence in a packed tensor."""

    if cu_seqlens is None:
        n = len(tensor_full)
        if remove_start + remove_end >= n:
            return tensor_full
        return tensor_full[remove_start : n - remove_end]

    shifted_parts = []
    num_seqs = cu_seqlens.shape[0] - 1
    for i in range(num_seqs):
        start = int(cu_seqlens[i].item())
        end = int(cu_seqlens[i + 1].item())
        if end - start > remove_start + remove_end:
            shifted_parts.append(tensor_full[start + remove_start : end - remove_end])
    return torch.cat(shifted_parts, dim=0) if shifted_parts else tensor_full


def _gather_logprobs_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    log_probs = torch.nn.functional.log_softmax(logits.float() / temperature, dim=-1)
    entropy = -torch.sum(log_probs.exp() * log_probs, dim=-1)
    log_probs_labels = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return log_probs_labels, entropy


def gather_logprobs_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather token log-probabilities and entropy from dense logits in chunks."""

    total = logits.shape[0]
    lp_parts, ent_parts = [], []
    for i in range(0, total, chunk_size):
        end = min(i + chunk_size, total)
        lp, ent = _gather_logprobs_entropy(logits[i:end], labels[i:end], temperature)
        lp_parts.append(lp)
        ent_parts.append(ent)
    return torch.cat(lp_parts), torch.cat(ent_parts)


def get_packed_mb_orig(mb_item: Any) -> dict[str, Any]:
    """Return the original micro-batch view from a dict or attribute object."""
    return mb_item["orig_mb"]


def get_packed_mb_padded(mb_item: Any) -> dict[str, Any]:
    """Return the padded model-input view from a dict or attribute object."""
    return mb_item["padded_mb"]


def prepare_packed_mb_inputs(mb_item: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepare model inputs and training context from a packed micro-batch item."""

    inputs = get_packed_mb_padded(mb_item).copy()
    pad_length = inputs.pop("_pad_length", 0)
    sp_pad_size = inputs.pop("_sp_pad_size", 0)
    input_ids_rolled = inputs.pop("_input_ids_rolled", None)

    ctx = {
        "model_inputs": inputs,
        "mb_input": get_packed_mb_orig(mb_item),
        "pad_length": pad_length,
        "sp_pad_size": sp_pad_size,
    }
    if input_ids_rolled is not None:
        ctx["mb_input"]["_input_ids_rolled"] = input_ids_rolled

    return inputs, ctx


def compute_ce_loss_sp(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    sp_size: int,
    sp_group: Any,
    sp_rank: int,
    sp_pad_size: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return SP-wide CE sum and valid-token count without normalization.

    ``logits`` is SP-local ``[B, T_local, V]``. ``labels`` is the full,
    unpadded ``[B, T]`` tensor, already aligned to prediction positions, with
    ignored targets set to -100. Shifting and loss scaling belong to callers.
    """
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            "CE expects logits [batch, local_tokens, vocab] and labels [batch, tokens], "
            f"got {logits.shape} and {labels.shape}"
        )
    if logits.shape[0] != labels.shape[0]:
        raise ValueError("CE logits and labels must have the same batch size")
    if sp_size < 1 or not 0 <= sp_rank < sp_size:
        raise ValueError(f"invalid sequence parallel size/rank: size={sp_size}, rank={sp_rank}")
    if sp_size > 1:
        if sp_group is None:
            raise RuntimeError("sequence parallel size is greater than one but sp_group is missing")
        if dist.get_world_size(group=sp_group) != sp_size:
            raise ValueError("sequence parallel size does not match sp_group")

    ignore_index = -100
    labels = labels.to(logits.device)
    # Labels are replicated across SP ranks; summing this count again would
    # count each target sp_size times.
    valid_tokens = (labels != ignore_index).sum(dtype=torch.float32)
    actual_pad_size = (sp_size - labels.size(-1) % sp_size) % sp_size
    if actual_pad_size:
        labels = F.pad(labels, (0, actual_pad_size), value=ignore_index)
    if actual_pad_size != sp_pad_size:
        raise RuntimeError(
            "CE target padding does not match model padding: "
            f"expected {sp_pad_size}, got {actual_pad_size}"
        )
    if sp_size > 1:
        labels = slice_input_tensor(
            labels,
            dim=1,
            group=sp_group,
            rank=sp_rank,
        )
    if labels.shape != logits.shape[:-1]:
        raise RuntimeError(
            "CE labels and logits use different sequence shards: "
            f"labels={labels.shape}, logits={logits.shape}"
        )

    loss_sum = ops.cross_entropy_loss(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        reduction="sum",
        ignore_index=ignore_index,
    )
    if sp_size > 1:
        # Every rank must participate, including shards with no valid targets.
        # The differentiable SUM preserves the SP backward compensation.
        loss_sum = dist_nn.all_reduce(loss_sum, op=dist.ReduceOp.SUM, group=sp_group)
    return loss_sum, valid_tokens
