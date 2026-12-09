"""Packed RL training helpers for TorchTurboEngine."""

from .mtp import build_packed_mtp_targets, count_packed_mtp_valid_tokens

from .packed import (
    compute_ce_loss_sp,
    gather_logprobs_entropy,
    get_packed_mb_orig,
    get_packed_mb_padded,
    prepare_packed_mb_inputs,
    shifted_packed_tensor,
)

__all__ = [
    "build_packed_mtp_targets",
    "compute_ce_loss_sp",
    "count_packed_mtp_valid_tokens",
    "gather_logprobs_entropy",
    "get_packed_mb_orig",
    "get_packed_mb_padded",
    "prepare_packed_mb_inputs",
    "shifted_packed_tensor",
]
