"""Portable shared-KV block sparse attention for packed causal MLA."""

import torch

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="generic_block_sparse_attention",
    impl_name="torch_generic_block_sparse_attention",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchGenericBlockSparseAttention(OpImpl):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        scale: float,
        *,
        lengths_q: tuple[int, ...],
        lengths_kv: tuple[int, ...],
        value_dim: int,
        block_size: int,
    ) -> torch.Tensor:
        with torch.autocast(device_type=q.device.type, enabled=False):
            offsets = torch.arange(block_size, device=q.device)
            slots = torch.arange(indices.size(1), device=q.device)
            parts = []
            qa = ka = 0
            for nq, nk in zip(lengths_q, lengths_kv, strict=True):
                for start in range(qa, qa + nq, 8):
                    end = min(start + 8, qa + nq)
                    visible = torch.arange(start - qa, end - qa, device=q.device) + nk - nq + 1
                    complete = visible // block_size
                    ids = indices[start:end].long()
                    valid = (slots < counts[start:end, None]) & (ids >= 0) & (ids < complete[:, None])
                    # The final incomplete block is implicit, even when no complete block was selected.
                    blocks = torch.cat((ids, complete[:, None]), dim=1)
                    valid = torch.cat((valid, (visible % block_size != 0)[:, None]), dim=1)
                    tokens = (blocks[..., None] * block_size + offsets).flatten(1)
                    keep = valid.repeat_interleave(block_size, dim=1) & (tokens < visible[:, None])
                    keys = k[ka + tokens.masked_fill(~keep, 0), 0].float().masked_fill(~keep[..., None], 0)
                    logits = torch.einsum("thd,tkd->thk", q[start:end].float(), keys) * scale
                    logits.masked_fill_(~keep[:, None], torch.finfo(torch.float32).min)
                    probs = logits.softmax(-1).masked_fill(~keep[:, None], 0)
                    parts.append(torch.einsum("thk,tkd->thd", probs, keys[..., :value_dim]).to(q.dtype))
                qa += nq
                ka += nk
            return torch.cat(parts)
