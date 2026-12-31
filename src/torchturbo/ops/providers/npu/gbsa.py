"""Ascend A3 shared-KV GBSA and its query-sparse backward.

The external cann_ops_transformer extension must provide the forward and
metadata APIs from ops-transformer 135c138c40 and the gradient API from 7bf81ec59b.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import accumulate

import torch
from torch.nn.utils.rnn import pad_sequence

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op


def _load_ops():
    from cann_ops_transformer import ops

    return ops


def _cu(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(list(accumulate(lengths, initial=0)), device=device, dtype=torch.int64)


def _groups(lengths: tuple[int, ...]) -> Iterator[slice]:
    """Limit padded gradient indices to at most twice the packed row count."""
    start = total = capacity = 0
    for i, length in enumerate(lengths):
        if max(capacity, length) * (i - start + 1) > 2 * (total + length):
            yield slice(start, i)
            start, total, capacity = i, 0, 0
        total += length
        capacity = max(capacity, length)
    yield slice(start, len(lengths))


def _padded(x: torch.Tensor, lengths: tuple[int, ...], fill: int) -> torch.Tensor:
    if len(lengths) == 1:
        return x[None, None]
    return pad_sequence(x.split(lengths), batch_first=True, padding_value=fill).unsqueeze(1)


class _SharedKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, ids, counts, scale, lengths_q, lengths_kv):
        kernels = _load_ops()
        # Pattern 4 packs the query axis across all samples. Mode 1 adds the
        # causal tail outside the complete-block budget in both directions.
        pattern = (ids.unsqueeze(0), counts.unsqueeze(0))
        opts = {
            "cu_seqlens_q": _cu(lengths_q, q.device),
            "cu_seqlens_kv": _cu(lengths_kv, q.device),
            "layout_q": "TND",
            "layout_kv": "TND",
            "layout_sparse_pattern": 4,
            "mask_mode": 1,
            "softmax_precision": 0,
            "residual_block_mode": 1,
        }
        metadata = kernels.generic_block_sparse_attention_metadata(
            *pattern,
            64,
            1,
            576,
            [1, 4],
            max_seqlen_q=max(lengths_q),
            max_seqlen_kv=max(lengths_kv),
            **opts,
        )
        out, lse = kernels.generic_block_sparse_attention(
            q,
            k,
            k[..., :512],
            *pattern,
            [1, 4],
            metadata=metadata,
            softmax_scale=scale,
            return_softmax_lse=True,
            **opts,
        )
        ctx.save_for_backward(q, k, ids, counts, out, lse)
        ctx.scale, ctx.lengths_q, ctx.lengths_kv = scale, lengths_q, lengths_kv
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, ids, counts, out, lse = ctx.saved_tensors
        kernels = _load_ops()
        q_start = kv_start = 0
        dqs, dks = [], []
        for group in _groups(ctx.lengths_q):
            lq, lk = ctx.lengths_q[group], ctx.lengths_kv[group]
            rows = slice(q_start, q_start + sum(lq))
            keys = k[kv_start : kv_start + sum(lk)]
            # QSAG pattern 0 uses [B, Nkv, Qcap, topk] and no metadata.
            dq, dk, dv = kernels.generic_block_sparse_attention_grad(
                q[rows],
                keys,
                keys[..., :512],
                grad_out[rows].contiguous(),
                out[rows],
                lse[rows],
                _padded(ids[rows], lq, -1),
                _padded(counts[rows], lq, 0),
                [1, 4],
                cu_seqlens_q=_cu(lq, q.device),
                cu_seqlens_kv=_cu(lk, q.device),
                layout_q="TND",
                layout_kv="TND",
                layout_sparse_pattern=0,
                softmax_scale=ctx.scale,
                mask_mode=1,
                softmax_precision=0,
                residual_block_mode=1,
            )
            dk[..., :512].add_(dv)
            dqs.append(dq)
            dks.append(dk)
            q_start = rows.stop
            kv_start += sum(lk)
        dq = dqs[0] if len(dqs) == 1 else torch.cat(dqs)
        dk = dks[0] if len(dks) == 1 else torch.cat(dks)
        return dq, dk, None, None, None, None, None


@register_op(
    op_name="generic_block_sparse_attention",
    impl_name="npu_generic_block_sparse_attention",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuGenericBlockSparseAttention(OpImpl):
    def available(self) -> bool:
        try:
            kernels = _load_ops()
            return (
                callable(kernels.generic_block_sparse_attention_metadata)
                and callable(kernels.generic_block_sparse_attention)
                and callable(kernels.generic_block_sparse_attention_grad)
            )
        except (ImportError, AttributeError, OSError, RuntimeError):
            return False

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
        if (
            q.shape[1:] not in ((32, 576), (64, 576))
            or k.shape[1:] != (1, 576)
            or value_dim != 512
            or block_size != 4
            or q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
        ):
            raise ValueError(
                "A3 GBSA MLA requires FP16/BF16, 32 or 64 Q heads, one KV head, D=576, Dv=512 and block size 4"
            )
        if (
            torch.are_deterministic_algorithms_enabled()
            and torch.is_grad_enabled()
            and (q.requires_grad or k.requires_grad)
        ):
            raise RuntimeError("A3 GBSA MLA backward does not support deterministic execution")
        # A3 shared-KV GBSA requires 64 heads. Each head has its own softmax,
        # so slicing the result also zeros the extra heads' upstream gradients.
        heads = q.size(1)
        if heads == 32:
            q = torch.nn.functional.pad(q, (0, 0, 0, 32))
        output = _SharedKV.apply(
            q.contiguous(),
            k.contiguous(),
            indices.contiguous(),
            counts.contiguous(),
            scale,
            lengths_q,
            lengths_kv,
        )
        return output[:, :heads] if heads == 32 else output
