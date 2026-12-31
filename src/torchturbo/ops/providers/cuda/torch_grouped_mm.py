from __future__ import annotations

import torch
import torch.nn.functional as F

from torchturbo.runtime import TurboDevice

from ...base import OpImpl, OpImplKind
from ...registry import register_op
from ..native.grouped_matmul import TorchGroupedMatmul, empty_bank_matmul


class _ContiguousGradOutput(torch.autograd.Function):
    """Ensure backward grad_output passed to F.grouped_mm is contiguous.

    PyTorch native ``_grouped_mm`` backward requires contiguous (or valid
    2D-strided) grad_output and rejects broadcast 0-stride tensors such as
    those produced by ``out.sum().backward()``.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.contiguous()


def _can_use_grouped_mm(
    x: torch.Tensor,
    bank: torch.Tensor,
    *,
    trans_b: bool,
) -> bool:
    if not hasattr(F, "grouped_mm"):
        return False
    if not (x.is_cuda and bank.is_cuda):
        return False
    if x.ndim != 2 or bank.ndim != 3:
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if bank.dtype != x.dtype:
        return False
    in_features = x.shape[-1]
    out_features = bank.shape[-2] if trans_b else bank.shape[-1]
    return in_features % 8 == 0 and out_features % 8 == 0


def _grouped_mm_bank(
    x: torch.Tensor,
    bank: torch.Tensor,
    counts: torch.Tensor,
    *,
    trans_b: bool,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return empty_bank_matmul(x, bank, trans_b)
    if not _can_use_grouped_mm(x, bank, trans_b=trans_b):
        return TorchGroupedMatmul()(x, bank, counts, trans_b=trans_b)

    x_contig = x if x.is_contiguous() else x.contiguous()
    w_3d = bank.transpose(-1, -2) if trans_b else bank
    offs = counts.to(device=x.device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    out = F.grouped_mm(x_contig, w_3d, offs=offs)
    return _ContiguousGradOutput.apply(out)


@register_op(
    op_name="grouped_matmul",
    impl_name="torch_grouped_mm",
    kind=OpImplKind.CUSTOM,
    priority=-1,
    devices=(TurboDevice.CUDA,),
)
class TorchGroupedMM(OpImpl):
    """CUDA grouped matmul backed by native ``torch.nn.functional.grouped_mm``.

    Eliminates the per-expert Python loop and host-device ``.tolist()`` sync of
    :class:`TorchGroupedMatmul` without requiring external C++/CUTLASS wheels.
    Registered with ``priority=-1`` so it is opt-in via
    ``engine_config.ops.overrides.grouped_matmul: torch_grouped_mm``.
    """

    def available(self) -> bool:
        return hasattr(F, "grouped_mm") and torch.cuda.is_available()

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | tuple[torch.Tensor, ...],
        tokens_per_expert: torch.Tensor,
        *,
        trans_b: bool = False,
    ) -> torch.Tensor:
        if isinstance(weight, torch.Tensor):
            if weight.ndim != 3:
                raise ValueError(
                    "grouped_matmul expects weight with shape (experts, in_features, out_features)."
                )
            counts_t = (
                tokens_per_expert
                if isinstance(tokens_per_expert, torch.Tensor)
                else torch.tensor(tokens_per_expert, device=x.device, dtype=torch.int32)
            )
            if counts_t.numel() != weight.shape[0]:
                raise ValueError(
                    "tokens_per_expert must match the number of expert weight slices."
                )
            return _grouped_mm_bank(x, weight, counts_t, trans_b=trans_b)

        banks = weight
        if any(bank.ndim != 3 for bank in banks):
            raise ValueError(
                "grouped_matmul expects weight with shape (experts, in_features, out_features)."
            )
        counts_t = (
            tokens_per_expert
            if isinstance(tokens_per_expert, torch.Tensor)
            else torch.tensor(tokens_per_expert, device=x.device, dtype=torch.int32)
        )
        if counts_t.numel() != sum(bank.shape[0] for bank in banks):
            raise ValueError(
                "tokens_per_expert must match the number of expert weight slices."
            )

        bank_counts = counts_t.split([bank.shape[0] for bank in banks])
        chunks = x.split([int(c.sum().item()) for c in bank_counts])
        outputs = [
            _grouped_mm_bank(chunk, bank, c, trans_b=trans_b)
            for chunk, bank, c in zip(chunks, banks, bank_counts)
        ]
        if outputs:
            return torch.cat(outputs, dim=0)
        out_features = banks[0].shape[-2] if trans_b else banks[0].shape[-1]
        return x.new_empty((0, out_features))
