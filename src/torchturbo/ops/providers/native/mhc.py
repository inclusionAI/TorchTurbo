"""PyTorch delayed mHC mixing and Sinkhorn normalization."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ...base import OpImpl, OpImplKind
from ...registry import register_op


_SINKHORN_ITERS = 20


@register_op(
    op_name="mhc_pre_sinkhorn_premix",
    impl_name="torch_mhc_pre_sinkhorn_premix",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchMhcPreSinkhornPremix(OpImpl):
    def __call__(
        self, x: torch.Tensor, phi: torch.Tensor, alpha: torch.Tensor, bias: torch.Tensor,
        premix: torch.Tensor, hc_eps: float, norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collapse with the incoming mix and compute the next sublayer's mix."""
        n = x.size(2)
        flat = x.flatten(2).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
        mixes = F.linear(flat, phi) * inv_rms
        pre, post, comb = mixes.split((n, n, n * n), dim=-1)
        pre = torch.sigmoid(pre * alpha[0] + bias[:n]) + hc_eps
        post = 2 * torch.sigmoid(post * alpha[1] + bias[n:2 * n])
        comb = comb.unflatten(-1, (n, n)) * alpha[2] + bias[2 * n:].view(n, n)

        # Softmax supplies the first row normalization.
        comb = comb.softmax(-1) + hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)
        for _ in range(_SINKHORN_ITERS - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + hc_eps)

        hidden = (premix.unsqueeze(-1) * x.float()).sum(dim=2)
        return hidden.to(x.dtype), post, comb.flatten(-2), pre


@register_op(
    op_name="mhc_post",
    impl_name="torch_mhc_post",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class TorchMhcPost(OpImpl):
    def __call__(
        self, residual: torch.Tensor, comb: torch.Tensor, x: torch.Tensor, post: torch.Tensor,
    ) -> torch.Tensor:
        """Combine the residual streams and the new sublayer output in FP32."""
        b, s, n, d = residual.shape
        mixed = torch.bmm(
            comb.reshape(b * s, n, n).transpose(-1, -2),
            residual.reshape(b * s, n, d).float(),
        )
        mixed += post.reshape(b * s, n, 1) * x.reshape(b * s, 1, d).float()
        return mixed.reshape(b, s, n, d).to(x.dtype)
