"""Ascend compressed sparse attention kernels."""
from __future__ import annotations

from itertools import accumulate, pairwise

import torch

from torchturbo.runtime import TurboDevice
from torchturbo.utils.functools import cache

from ..._csa import csa_offsets, query_ranges
from ...base import OpImpl, OpImplKind
from ...registry import register_op
from ..native.csa import TorchCsaKlTarget, _teacher_probabilities

_AVAILABILITY_ERRORS = (ImportError, AttributeError, OSError, RuntimeError)


def _load_ops():
    """Load the compressed-indexer extension only on Ascend."""
    from cann_ops_transformer import ops as cann_ops

    return cann_ops


def _dependencies_importable() -> bool:
    try:
        import torch_npu  # noqa: F401
    except _AVAILABILITY_ERRORS:
        return False
    npu_module = getattr(torch, "npu", None)
    if npu_module is None:
        return False
    try:
        return bool(npu_module.is_available())
    except _AVAILABILITY_ERRORS:
        return False


def _ops_available(*op_names: str) -> bool:
    """Return whether the named CANN ops are callable on this host.

    Availability probes must never execute an operator and must convert missing
    dependencies into ``False`` instead of raising.
    """

    if not _dependencies_importable():
        return False
    try:
        cann_ops = _load_ops()
        return all(callable(getattr(cann_ops, name, None)) for name in op_names)
    except _AVAILABILITY_ERRORS:
        return False


def _kernel_inputs(q, k, w, rows, key_slice):
    if len(rows) != len(q):
        q, w = q.index_select(0, rows), w.index_select(0, rows)
    dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    return q.to(dtype).contiguous(), k[key_slice, None].to(dtype).contiguous(), w.float().contiguous()


class _SparseIndexerKLLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w, indices, target, opts, sizes):
        kernels = _load_ops()
        metadata = kernels.sparse_lightning_indexer_kl_loss_grad_metadata(
            q.size(1), k.size(1), q.size(2), topk=indices.size(-1), **opts, **sizes,
        )
        dq, dk, dw, pred = kernels.sparse_lightning_indexer_kl_loss_grad(
            q, k, w, indices, target, metadata=metadata, **opts,
        )
        ctx.save_for_backward(dq, dk, dw)
        ctx.dtypes = (q.dtype, k.dtype, w.dtype)
        terms = target * (target.clamp_min(1e-10).log() - pred.float().clamp_min(1e-10).log())
        return terms.masked_fill(indices < 0, 0).sum()

    @staticmethod
    def backward(ctx, grad_output):
        grads = [(grad.float() * grad_output.float()).to(dtype)
                 for grad, dtype in zip(ctx.saved_tensors, ctx.dtypes)]
        return (*grads, None, None, None, None)


@cache
@torch.inference_mode(False)
def _compressed_queries(
    offsets: tuple[int, ...], query_offset: int, length: int, block_size: int, device: torch.device,
):
    """Compact Lightning queries, skipping prefixes without a complete key."""
    ranges = query_ranges(offsets, query_offset, length)
    spans = [(start, left, end) for start, left, end in ranges if end - start >= block_size]
    lengths_q = [end - left for _, left, end in spans]
    lengths_k = [(end - start) // block_size for start, _, end in spans]
    tails = [(end - start) % block_size for start, _, end in spans]
    q = list(accumulate(lengths_q, initial=0))
    k = list(accumulate(lengths_k, initial=0))
    cu_q = torch.tensor(q, dtype=torch.int32, device=device)
    opts = {
        "cu_seqlens_q": cu_q, "cu_seqlens_k": torch.tensor(k, dtype=torch.int32, device=device),
        "cmp_residual_k": torch.tensor(tails, dtype=torch.int32, device=device),
        "layout_q": "TND", "layout_k": "TND", "mask_mode": 3, "cmp_ratio": block_size,
    }
    sizes = {
        "batch_size": len(spans),
        "max_seqlen_q": max(lengths_q, default=0),
        "max_seqlen_k": max(lengths_k, default=0),
    }

    # Complete keys for the intersecting samples are contiguous in the global pool.
    first = sum((b - a) // block_size for a, b in pairwise(offsets) if b <= query_offset)
    rows = torch.arange(q[-1], device=device)
    if not spans:
        return rows, rows, slice(first, first), opts, sizes
    sample = torch.bucketize(rows, cu_q[1:-1], right=True)
    starts = torch.tensor([start for start, _, _ in spans], dtype=torch.int32, device=device)[sample]
    if q[-1] != length:
        shifts = [left - query_offset - q[i] for i, (_, left, _) in enumerate(spans)]
        rows = rows + torch.tensor(shifts, device=device)[sample]
    return rows, starts, slice(first, first + k[-1]), opts, sizes


def _restore_slots(slots, rows, length, topk):
    if len(rows) == length and slots.size(1) == topk:
        return slots
    padded = slots.new_full((length, topk), -1)
    padded[:, :slots.size(1)].index_copy_(0, rows, slots)
    return padded


@register_op(
    op_name="csa_indexer",
    impl_name="npu_csa_indexer",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuCsaIndexer(OpImpl):
    def available(self) -> bool:
        return _ops_available("lightning_indexer", "lightning_indexer_metadata")

    @torch.no_grad()
    def __call__(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        weights: torch.Tensor,
        cu_seq_lens: torch.Tensor,
        *,
        query_offset: int,
        block_size: int,
        topk: int,
        train_indexer: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
        rows, starts, key_slice, opts, sizes = _compressed_queries(
            csa_offsets(cu_seq_lens), query_offset, len(query), block_size, query.device,
        )
        if not len(rows):
            ids = query.new_full((len(query), topk), -1, dtype=torch.int32)
            counts = query.new_zeros((len(query),), dtype=torch.int32)
            return ids, counts, (query, keys, weights, ids) if train_indexer else None

        full = len(rows) == len(query)
        q, k, w = _kernel_inputs(query, keys, weights, rows, key_slice)
        kernels = _load_ops()
        metadata = kernels.lightning_indexer_metadata(q.size(1), k.size(1), q.size(2), topk, **opts, **sizes)
        indices, _ = kernels.lightning_indexer(q, k, w, topk, metadata=metadata, return_value=0, **opts)
        selected = indices[:, 0].int()

        # CANN can fill unused slots with zero, which is also a valid block ID.
        pos = rows + query_offset
        visible = ((pos - starts + 1) // block_size)[:, None]
        valid = (selected >= 0) & (selected < visible)
        valid &= torch.arange(selected.size(1), device=pos.device) < visible
        counts = valid.sum(1, dtype=torch.int32)

        # Use vector-core float sort only for exactly representable block IDs.
        ordered = selected.masked_fill(~valid, len(keys))
        if len(keys) < 2**24:
            ordered = ordered.float()
        ids = ordered.sort(dim=1).values.int()
        ids.masked_fill_(ids == len(keys), -1)
        ids = _restore_slots(ids, rows, len(query), topk)
        if not full:
            counts = counts.new_zeros((len(query),)).index_copy_(0, rows, counts)
        student = None
        if train_indexer:
            slots = _restore_slots(selected.masked_fill(~valid, -1), rows, len(query), topk)
            student = (query, keys, weights, slots)
        return ids, counts, student


@register_op(
    op_name="csa_indexer_kl_loss",
    impl_name="npu_csa_indexer_kl_loss",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuCsaIndexerKlLoss(OpImpl):
    def available(self) -> bool:
        return _ops_available(
            "sparse_lightning_indexer_kl_loss_grad", "sparse_lightning_indexer_kl_loss_grad_metadata",
        )

    def __call__(
        self, query: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor,
        indices: torch.Tensor, target: torch.Tensor, cu_seq_lens: torch.Tensor,
        *, query_offset: int, block_size: int,
    ) -> torch.Tensor:
        rows, _, key_slice, opts, sizes = _compressed_queries(
            csa_offsets(cu_seq_lens), query_offset, len(query), block_size, query.device,
        )
        if not len(rows):
            # Padding-only ranks still participate in the keys' reduce-scatter.
            return query[:0].float().sum() + keys[:0].float().sum() + weights[:0].float().sum()
        q, k, w = _kernel_inputs(query, keys, weights, rows, key_slice)
        if len(rows) != len(query):
            indices, target = indices.index_select(0, rows), target.index_select(0, rows)
        return _SparseIndexerKLLoss.apply(
            q, k, w, indices[:, None].contiguous(), target[:, None].detach().float().contiguous(), opts, sizes,
        )


@register_op(
    op_name="csa_kl_target",
    impl_name="npu_csa_kl_target",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuCsaKlTarget(TorchCsaKlTarget):
    def available(self) -> bool:
        try:
            from ._csa_kl_gather import gather_pair
            from ._csa_kl_target import fused_kl_target
        except _AVAILABILITY_ERRORS:
            return False
        return callable(gather_pair) and callable(fused_kl_target)

    @torch.no_grad()
    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, indices: torch.Tensor, cu_seq_lens: torch.Tensor,
        *, query_offset: int, block_size: int, value_dim: int, softmax_scale: float,
    ) -> torch.Tensor:
        # The Ascend gather reads 512 four-token blocks with signed 32-bit offsets.
        if (block_size != 4 or indices.size(1) != 512 or value_dim != 512
                or key.size(-1) != 576 or len(key) * value_dim >= 2**31):
            return super().__call__(
                query, key, indices, cu_seq_lens, query_offset=query_offset,
                block_size=block_size, value_dim=value_dim, softmax_scale=softmax_scale,
            )

        rows, starts, *_ = _compressed_queries(
            csa_offsets(cu_seq_lens), query_offset, len(query), block_size, query.device,
        )
        if not len(rows):
            return query.new_zeros(indices.shape, dtype=torch.float32)
        full = len(rows) == len(query)
        ids = indices if full else indices.index_select(0, rows)
        pos = rows + query_offset
        first = (starts[:, None] + ids.int() * block_size).masked_fill(ids < 0, -1)
        # The kernels consume absolute token offsets and -1 for unused slots.
        end = pos.int() + 1
        tail_start = end - (end - starts) % block_size
        tail = tail_start[:, None] + torch.arange(block_size - 1, device=pos.device, dtype=torch.int32)
        tail.masked_fill_(tail >= end[:, None], -1)

        q = query if full else query.index_select(0, rows)
        q, qr = q.float().tensor_split((value_dim,), dim=-1)
        k, kr = key[:, 0].float().tensor_split((value_dim,), dim=-1)
        if q.size(1) == 32:
            from ._csa_kl_target import fused_kl_target

            target = fused_kl_target(q, qr, k, kr, first, tail, softmax_scale)
        else:
            from ._csa_kl_gather import gather_pair

            target = _teacher_probabilities(
                q, qr, k.contiguous(), kr.contiguous(), first, tail, softmax_scale,
                gather=gather_pair, chunk_size=32,
            )
        if full:
            return target
        return target.new_zeros(indices.shape).index_copy_(0, rows, target)
