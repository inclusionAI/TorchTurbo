"""PyTorch sparse MLA over packed, right-aligned TND query shards."""

from __future__ import annotations

import torch

from ...base import OpImpl, OpImplKind
from ...registry import register_op


def _bounds(cu, tensor):
    if cu is None:
        return tensor.new_tensor([0, tensor.size(0)], dtype=torch.long)
    return cu.long()


def _attend(query, kv, indices, sinks, scale):
    # Match the reference online softmax: round unnormalized weights to
    # the KV dtype in each 64-slot block and accumulate in FP32.
    q = query.float()
    maximum = torch.full_like(q[..., 0], -1e30)
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros_like(q)
    for slots in indices.split(64, dim=-1):
        values = kv.index_select(0, slots.clamp_min(0).flatten()).unflatten(0, slots.shape).float()
        scores = (q @ values.transpose(-1, -2)) * scale
        scores = scores.masked_fill(slots[:, None, :] < 0, -torch.inf)
        next_max = torch.maximum(maximum, scores.amax(dim=-1))
        rescale = torch.exp(maximum - next_max)
        weights = torch.exp(scores - next_max.unsqueeze(-1))
        denominator = denominator * rescale + weights.sum(dim=-1)
        numerator = numerator * rescale.unsqueeze(-1) + weights.to(kv.dtype).float() @ values
        maximum = next_max

    # The sink contributes only to the denominator. Keep empty rows finite.
    delta = torch.where(denominator > 0, sinks.float() - maximum, 0.0)
    shift = delta.clamp_min(0)
    rescale = torch.exp(-shift)
    denominator = denominator * rescale + torch.exp(delta - shift)
    return (numerator * rescale.unsqueeze(-1) / denominator.unsqueeze(-1)).to(query.dtype)


@register_op(
    op_name="sparse_flash_mla",
    impl_name="torch_sparse_flash_mla",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchSparseFlashMla(OpImpl):
    def __call__(
        self,
        query: torch.Tensor,
        ori_kv: torch.Tensor | None,
        cmp_kv: torch.Tensor | None,
        cmp_sparse_indices: torch.Tensor | None,
        cmp_residual_kv: torch.Tensor | None,
        sinks: torch.Tensor,
        softmax_scale: float,
        cmp_ratio: int,
        ori_win_left: int,
        ori_win_right: int,
        *,
        cu_seq_lens_q: torch.Tensor | None = None,
        cu_seq_lens_ori_kv: torch.Tensor | None = None,
        cu_seq_lens_cmp_kv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend to each sample's sliding window and visible compressed blocks."""
        if ori_kv is None:
            raise ValueError("Sparse MLA requires original KV rows.")
        if query.size(0) == 0:
            zero = ori_kv[:0].sum() + sinks[:0].sum()
            if cmp_kv is not None:
                zero = zero + cmp_kv[:0].sum()
            return query + zero.to(query.dtype)

        # Each prefix ends at the last query on this shard. Counting back
        # from that end gives the causal boundary without a global SP rank.
        rows = torch.arange(query.size(0), device=query.device)
        q_cu = _bounds(cu_seq_lens_q, query)
        sample = torch.bucketize(rows, q_cu[1:], right=True)
        remaining = q_cu[sample + 1] - rows - 1
        orig_cu = _bounds(cu_seq_lens_ori_kv, ori_kv)
        start, stop = orig_cu[sample], orig_cu[sample + 1]
        pos = stop - remaining - 1
        width = min(ori_kv.size(0), ori_win_left + ori_win_right + 1)
        slots = (pos - ori_win_left).clamp_min(0)[:, None] + torch.arange(width, device=query.device)
        limit = torch.minimum(stop, pos + ori_win_right + 1)
        slots.masked_fill_((slots < start[:, None]) | (slots >= limit[:, None]), -1)
        kv = ori_kv[:, 0]

        if cmp_kv is not None:
            cmp_cu = _bounds(cu_seq_lens_cmp_kv, cmp_kv)
            base = cmp_cu[sample]
            count = cmp_cu[sample + 1] - base
            # A partial tail advances query positions without adding a KV block.
            residual = (stop - start) % cmp_ratio if cmp_residual_kv is None else cmp_residual_kv[sample]
            visible = (count * cmp_ratio + residual - remaining) // cmp_ratio
            if cmp_sparse_indices is None:
                # HCA attends to every completed compressed block.
                picks = torch.arange(cmp_cu.diff().max(), device=query.device)[None, :]
                valid = picks < visible[:, None]
                compressed = torch.where(valid, picks + base[:, None] + kv.size(0), -1)
            elif cmp_sparse_indices.size(-1) >= cmp_kv.size(0):
                # When top-k covers every block, preserve the reference's
                # global column order and width for BF16 softmax reductions.
                # A final dummy column absorbs all padding and future picks.
                picks = cmp_sparse_indices[:, 0].long()
                valid = (picks >= 0) & (picks < visible[:, None])
                columns = torch.where(valid, base[:, None] + picks, cmp_kv.size(0))
                compressed = picks.new_full((query.size(0), cmp_kv.size(0) + 1), -1)
                compressed.scatter_(1, columns, columns + kv.size(0))
                compressed = compressed[:, :-1]
            else:
                # CSA may pad unused slots with -1 or repeated block IDs.
                picks = cmp_sparse_indices[:, 0].long()
                picks = picks.masked_fill(picks < 0, cmp_kv.size(0)).sort(dim=-1).values
                valid = picks < visible[:, None]
                valid[:, 1:] &= picks[:, 1:] != picks[:, :-1]
                compressed = torch.where(valid, picks + base[:, None] + kv.size(0), -1)
            slots = torch.cat((slots, compressed), dim=-1)
            kv = torch.cat((kv, cmp_kv[:, 0]), dim=0)

        return _attend(query, kv, slots, sinks, softmax_scale)
