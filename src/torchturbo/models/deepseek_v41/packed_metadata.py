"""Packed sample, compression block and query metadata for DeepSeek V4.1."""

import torch

from ...utils.functools import cache


@cache
def _packed_compress_block_metadata(
    attention_mask: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-row metadata for complete packed compression blocks."""
    bsz, seqlen = attention_mask.shape
    capacity = seqlen // ratio
    if capacity == 0:
        empty = attention_mask.new_empty((bsz, 0))
        empty_positions = position_ids.new_empty((bsz, 0))
        empty_starts = attention_mask.new_empty((bsz, 0), dtype=torch.long)
        empty_valid = torch.empty(
            (bsz, 0), dtype=torch.bool, device=attention_mask.device
        )
        return empty, empty_positions, empty_starts, empty_valid

    token_positions = torch.arange(seqlen, device=attention_mask.device).view(1, -1)
    positive = attention_mask > 0
    segment_starts = positive & torch.cat(
        (
            torch.ones_like(positive[:, :1]),
            attention_mask[:, 1:] != attention_mask[:, :-1],
        ),
        dim=1,
    )
    segment_start_positions = torch.cummax(
        torch.where(segment_starts, token_positions, torch.zeros_like(token_positions)),
        dim=1,
    ).values
    block_end_ids = torch.cat(
        (
            attention_mask[:, ratio - 1 :],
            attention_mask.new_zeros((bsz, ratio - 1)),
        ),
        dim=1,
    )
    block_candidates = (
        positive
        & ((token_positions - segment_start_positions).remainder(ratio) == 0)
        & (block_end_ids == attention_mask)
    )

    block_slots = (block_candidates.cumsum(dim=1) - 1).clamp_(
        min=0, max=capacity - 1
    )
    block_valid = (
        attention_mask.new_zeros((bsz, capacity), dtype=torch.long)
        .scatter_add_(1, block_slots, block_candidates.long())
        .bool()
    )
    block_ids = attention_mask.new_zeros((bsz, capacity)).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, attention_mask, 0),
    )
    block_positions = position_ids.new_zeros((bsz, capacity)).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, position_ids, 0),
    )
    block_starts = attention_mask.new_zeros(
        (bsz, capacity), dtype=torch.long
    ).scatter_add_(
        1,
        block_slots,
        torch.where(block_candidates, token_positions, 0),
    )

    max_blocks = int(block_valid.sum(dim=1).max().item())
    return (
        block_ids[:, :max_blocks],
        block_positions[:, :max_blocks],
        block_starts[:, :max_blocks],
        block_valid[:, :max_blocks],
    )


def packed_compress_kv_ids_and_positions(
    attention_mask: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_ids, block_positions, _, _ = _packed_compress_block_metadata(
        attention_mask, ratio, position_ids
    )
    return block_ids, block_positions


def packed_compress_mask(
    attention_mask: torch.Tensor,
    compress_kv_ids: torch.Tensor,
    compress_pos: torch.Tensor,
    ratio: int,
    position_ids: torch.LongTensor,
) -> torch.Tensor:
    current_ids = attention_mask.unsqueeze(-1)
    next_block_pos = ((position_ids.unsqueeze(-1) + 1) // ratio) * ratio
    return (compress_pos >= next_block_pos) | (compress_kv_ids != current_ids)


def _segment_spans(
    row: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    change = torch.nonzero(row[1:] != row[:-1]).flatten() + 1
    boundaries = torch.cat(
        [
            row.new_zeros(1, dtype=torch.long),
            change,
            row.new_tensor([row.numel()], dtype=torch.long),
        ]
    )
    starts, ends = boundaries[:-1], boundaries[1:]
    ids = row[starts]
    positive = ids > 0
    return starts[positive], ends[positive], ids[positive]
