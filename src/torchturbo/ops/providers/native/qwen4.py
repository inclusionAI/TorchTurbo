"""Default Qwen4 module call sites exposed to external operator plugins."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ...base import OpImpl, OpImplKind
from ...registry import register_op


@register_op(
    op_name="qsa_forward", impl_name="torch_qsa_forward",
    kind=OpImplKind.NATIVE, priority=0, devices=(),
)
class TorchQsaForward(OpImpl):
    def __call__(self, module: nn.Module, *args: Any, **kwargs: Any) -> Any:
        from torchturbo.models.qwen4_exp.qsa import qsa_forward

        return qsa_forward(module, *args, **kwargs)


@register_op(
    op_name="qwen4_rms_norm", impl_name="torch_qwen4_rms_norm",
    kind=OpImplKind.NATIVE, priority=0, devices=(),
)
class TorchQwen4RmsNorm(OpImpl):
    def __call__(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        from torchturbo.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRMSNorm

        return Qwen4ExpTextRMSNorm.forward(module, x)
