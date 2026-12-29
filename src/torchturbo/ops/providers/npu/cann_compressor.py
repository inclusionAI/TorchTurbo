"""CANN CSA2 prefill pooling for packed sequences."""

from __future__ import annotations

import torch

from torchturbo.runtime import TurboDevice

from ...base import OpImplKind
from ...registry import register_op
from ..native.csa2_compressor import TorchCsa2Compressor


_BLOCK_SIZE = 128


def _block_table(lengths: list[int], ratio: int) -> tuple[torch.Tensor, int]:
    # CANN prefill needs scratch pages around the first and last complete blocks.
    width = (max(lengths) + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    table = torch.zeros(len(lengths), width, dtype=torch.int32)
    next_page = 1
    capacity = table.numel()
    for segment, length in enumerate(lengths):
        read_end = min(ratio, length)
        write_start = max(length // ratio * ratio - ratio, 0)
        write_end = length
        for start, end in ((0, read_end), (write_start, write_end)):
            for column in range(start // _BLOCK_SIZE, (end - 1) // _BLOCK_SIZE + 1):
                if next_page < capacity and table[segment, column] == 0:
                    table[segment, column] = next_page
                    next_page += 1
    return table, next_page


@register_op(
    op_name="csa2_compressor",
    impl_name="cann_compressor",
    kind=OpImplKind.CUSTOM,
    priority=110,
    devices=(TurboDevice.NPU,),
)
class CannCompressor(TorchCsa2Compressor):
    def available(self) -> bool:
        try:
            from cann_ops_transformer import compressor

            return callable(compressor)
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

    def __call__(
        self, x: torch.Tensor, wkv: torch.Tensor, wgate: torch.Tensor,
        boundaries: torch.Tensor, num_blocks: int, head_dim: int,
    ) -> torch.Tensor:
        """Return packed complete blocks before RMSNorm and RoPE."""
        if not num_blocks:
            return super().__call__(x, wkv, wgate, boundaries, num_blocks, head_dim)
        if x.dtype != torch.bfloat16:
            raise ValueError("CANN CSA2 compressor requires BF16 activations.")
        hidden_size = x.size(-1)
        if head_dim != 512 or not 1024 <= hidden_size <= 10240 or hidden_size % 512:
            raise ValueError(
                "CANN CSA2 compressor requires head_dim=512 and hidden_size divisible by 512 in [1024, 10240]."
            )
        from cann_ops_transformer import compressor

        # The CANN kernel consumes only the valid TND prefix of the packed row.
        x = x.reshape(-1, x.size(-1))[:int(boundaries[-1])].contiguous()
        ratio = 2
        table, num_pages = _block_table(boundaries.diff().tolist(), ratio)
        state = x.new_zeros((num_pages, _BLOCK_SIZE, 2 * head_dim), dtype=torch.float32)
        ape = x.new_zeros((ratio, head_dim), dtype=torch.float32)
        latent = compressor(
            x, wkv.to(torch.bfloat16).contiguous(), wgate.to(torch.bfloat16).contiguous(),
            state, ape, ratio, state_block_table=table.to(x.device),
            cu_seqlens=boundaries.to(x.device), seqused=None, start_pos=None, coff=1, cache_mode=1,
        )
        return latent[:num_blocks]
