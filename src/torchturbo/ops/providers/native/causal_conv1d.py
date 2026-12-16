"""Native (fla) provider for the causal short-conv1d op.

Reference depthwise causal conv1d (with silu activation + varlen via
``cu_seqlens``) used on non-NPU hosts and as the correctness baseline.
``devices=()`` makes it a candidate everywhere; on NPU the AscendC custom
provider (priority=100) wins under `auto`.
"""

from __future__ import annotations

from ...base import OpImpl, OpImplKind
from ...registry import register_op


def _load_fla_causal_conv1d():
    try:
        from fla.modules.convolution import causal_conv1d
    except ImportError:
        from fla.modules.causal_conv1d import causal_conv1d
    return causal_conv1d


@register_op(
    op_name="causal_conv1d",
    impl_name="fla_causal_conv1d",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class FlaCausalConv1d(OpImpl):
    def available(self) -> bool:
        try:
            _load_fla_causal_conv1d()
        except ImportError:
            return False
        return True

    def __call__(
        self,
        x,
        weight=None,
        bias=None,
        residual=None,
        initial_state=None,
        output_final_state: bool = False,
        activation: str | None = None,
        cu_seqlens=None,
        **kwargs,
    ):
        causal_conv1d = _load_fla_causal_conv1d()
        return causal_conv1d(
            x=x,
            weight=weight,
            bias=bias,
            residual=residual,
            initial_state=initial_state,
            output_final_state=output_final_state,
            activation=activation,
            cu_seqlens=cu_seqlens,
            **kwargs,
        )
