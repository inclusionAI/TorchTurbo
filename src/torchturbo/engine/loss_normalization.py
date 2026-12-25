"""Engine-level loss normalization shared by the core and backends."""

from __future__ import annotations

import torch
import torch.distributed as dist


def compute_supervised_token_normalizer(
    num_items_in_batch: int | torch.Tensor,
    sp_size: int,
) -> float | torch.Tensor:
    """Compute the per-data-parallel normalizer for supervised-token loss.

    ``num_items_in_batch`` is summed across the framework world before
    sequence-parallel slicing. The normalizer removes duplicated SP rows and
    converts the count to the scale expected by each DP replica.
    """
    if torch.is_tensor(num_items_in_batch):
        if num_items_in_batch.numel() != 1:
            raise ValueError(
                "num_items_in_batch must be a scalar tensor, got shape "
                f"{tuple(num_items_in_batch.shape)}"
            )
        num_tokens = torch.div(
            num_items_in_batch.reshape(()), sp_size, rounding_mode="floor"
        )
    else:
        count = int(num_items_in_batch)
        if count <= 0:
            raise ValueError(f"num_items_in_batch must be positive, got {count}")
        num_tokens = count // sp_size
        if num_tokens == 0:
            raise ValueError(
                "num_items_in_batch yields 0 valid tokens per SP rank "
                f"(num_items_in_batch={count}, sp_size={sp_size})"
            )
    return num_tokens * sp_size / dist.get_world_size()
