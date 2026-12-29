"""PyTorch CSA2 pooling of complete token pairs in a packed row."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="csa2_compressor",
    impl_name="torch_csa2_compressor",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchCsa2Compressor(OpImpl):
    def __call__(
        self, x: torch.Tensor, wkv: torch.Tensor, wgate: torch.Tensor,
        boundaries: torch.Tensor, num_blocks: int, head_dim: int,
    ) -> torch.Tensor:
        """Return the packed latent before RMSNorm and RoPE."""
        # Skip the unpaired token at the end of each odd-length sample.
        lengths = boundaries.diff()
        tails = lengths.remainder(2)
        skipped = torch.repeat_interleave(
            tails.cumsum(0) - tails, lengths - tails, output_size=2 * num_blocks,
        )
        rows = torch.arange(2 * num_blocks, device=boundaries.device) + skipped
        rows = rows.to(x.device)
        kv = F.linear(x.float(), wkv.float()).reshape(-1, head_dim).index_select(0, rows)
        score = F.linear(x.float(), wgate.float()).reshape(-1, head_dim).index_select(0, rows)
        weights = score.view(num_blocks, 2, head_dim).softmax(dim=1)
        return (kv.view(num_blocks, 2, head_dim) * weights).sum(dim=1).to(x.dtype)
