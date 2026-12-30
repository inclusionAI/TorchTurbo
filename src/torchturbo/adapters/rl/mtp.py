"""Packed multi-token prediction target helpers for RL training."""

from __future__ import annotations

import torch


def _packed_mask_positions(
    cu_seqlens: torch.Tensor, mask_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map each packed policy-mask entry to its sequence and local offset."""
    # A sequence of length L contributes L - 1 next-token predictions.
    lengths = (cu_seqlens.diff() - 1).clamp_min(0)
    starts = lengths.cumsum(0) - lengths
    sequence = torch.repeat_interleave(lengths.long())
    if sequence.numel() != mask_tokens:
        raise ValueError("ppo_loss_mask does not match packed sequence lengths")
    offsets = torch.arange(mask_tokens, device=cu_seqlens.device) - starts[sequence]
    return sequence, offsets


def build_packed_mtp_targets(
    input_ids: torch.Tensor,
    ppo_loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    head_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build aligned CE labels and a response mask for one zero-based head.

    At position t, head h predicts token t + h + 2. The label is -100
    when that token belongs to the prompt or falls outside the sample.
    """
    if head_index < 0:
        raise ValueError(f"head_index must be non-negative, got {head_index}")
    if input_ids.ndim != 1 or ppo_loss_mask.ndim != 1 or cu_seqlens.ndim != 1:
        raise ValueError("MTP packed inputs must be one-dimensional")
    if cu_seqlens.numel() < 2 or cu_seqlens[[0, -1]].tolist() != [0, input_ids.numel()]:
        raise ValueError("cu_seqlens must cover input_ids starting at zero")

    sequence, offsets = _packed_mask_positions(cu_seqlens, ppo_loss_mask.numel())
    # Mask entry j targets token j + 1. Head h predicts it at j - (h + 1).
    shift = head_index + 1
    keep = offsets >= shift
    positions = (cu_seqlens[sequence[keep]] + offsets[keep] - shift).to(input_ids.device)
    labels = torch.zeros_like(input_ids)
    valid = torch.zeros_like(input_ids, dtype=torch.bool)
    labels[positions] = input_ids[positions + shift + 1]
    valid[positions] = ppo_loss_mask[keep.to(ppo_loss_mask.device)].to(
        device=input_ids.device, dtype=torch.bool
    )
    labels.masked_fill_(~valid, -100)
    return labels, valid


def count_packed_mtp_valid_tokens(
    ppo_loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Count response targets per head across the full packed batch."""
    if num_heads <= 0:
        raise ValueError(f"num_heads must be positive, got {num_heads}")

    _, offsets = _packed_mask_positions(cu_seqlens, ppo_loss_mask.numel())
    offsets = offsets.to(ppo_loss_mask.device)
    # Head h skips the first h + 1 policy targets of each sequence.
    response = ppo_loss_mask.bool()
    counts = [
        (response & (offsets >= head + 1)).sum(dtype=torch.float32)
        for head in range(num_heads)
    ]
    return torch.stack(counts)
