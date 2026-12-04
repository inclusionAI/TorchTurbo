"""Packed multi-token prediction target helpers for RL training."""

from __future__ import annotations

import torch


def _validate_packed_inputs(
    input_ids: torch.Tensor,
    ppo_loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> None:
    if input_ids.ndim != 1 or ppo_loss_mask.ndim != 1 or cu_seqlens.ndim != 1:
        raise ValueError("MTP packed inputs must be one-dimensional")
    if cu_seqlens.numel() < 2 or int(cu_seqlens[0]) != 0:
        raise ValueError("cu_seqlens must start at zero and contain at least one sequence")
    if int(cu_seqlens[-1]) != input_ids.numel():
        raise ValueError("cu_seqlens does not cover input_ids")
    sequence_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    expected_mask_tokens = int(torch.clamp(sequence_lengths - 1, min=0).sum())
    if ppo_loss_mask.numel() != expected_mask_tokens:
        raise ValueError(
            "ppo_loss_mask does not match packed sequence lengths: "
            f"expected {expected_mask_tokens}, got {ppo_loss_mask.numel()}"
        )


def build_packed_mtp_targets(
    input_ids: torch.Tensor,
    ppo_loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    head_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build sequence-position labels and response mask for one MTP head.

    ``ppo_loss_mask`` follows the packed policy-logprob layout: every sequence
    contributes ``sequence_length - 1`` entries. The returned tensors instead
    follow the original input position layout so they can be sequence-parallel
    sliced exactly like model logits.
    """

    if head_index < 0:
        raise ValueError(f"head_index must be non-negative, got {head_index}")
    _validate_packed_inputs(input_ids, ppo_loss_mask, cu_seqlens)

    target_offset = head_index + 2
    mask_offset = head_index + 1

    labels = torch.zeros_like(input_ids)
    valid = torch.zeros_like(input_ids, dtype=torch.bool)

    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(input_ids.device)
    sequence_id = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=input_ids.device), lengths
    )
    positions = torch.arange(input_ids.numel(), device=input_ids.device)
    pos_in_sequence = positions - cu_seqlens[:-1].to(input_ids.device)[sequence_id]

    has_target = pos_in_sequence + target_offset < lengths[sequence_id]
    target_positions = positions[has_target]
    labels[target_positions] = input_ids[target_positions + target_offset]

    mask_lengths = torch.clamp(lengths - 1, min=0)
    mask_cursors = torch.zeros_like(mask_lengths)
    mask_cursors[1:] = torch.cumsum(mask_lengths, dim=0)[:-1]
    mask_positions = mask_cursors[sequence_id] + mask_offset + pos_in_sequence
    valid[target_positions] = ppo_loss_mask[
        mask_positions[target_positions].to(ppo_loss_mask.device)
    ].bool()

    return labels, valid


def count_packed_mtp_valid_tokens(
    ppo_loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Count response targets independently for every MTP head."""

    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")

    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(ppo_loss_mask.device)
    mask_lengths = torch.clamp(lengths - 1, min=0)
    mask_cursors = torch.zeros_like(mask_lengths)
    mask_cursors[1:] = torch.cumsum(mask_lengths, dim=0)[:-1]
    positions = torch.arange(ppo_loss_mask.numel(), device=ppo_loss_mask.device)
    sequence_id = torch.searchsorted(mask_cursors, positions, right=True) - 1
    pos_in_mask = positions - mask_cursors[sequence_id]

    counts = []
    for head_index in range(num_heads):
        in_range = (pos_in_mask >= head_index + 1) & (
            pos_in_mask <= lengths[sequence_id] - 2
        )
        counts.append(ppo_loss_mask[in_range].sum(dtype=torch.float32))
    return torch.stack(counts)
