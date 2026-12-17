"""Native FLA provider for the causal short-conv1d operation.

This provider implements depthwise causal convolution with optional SiLU
activation and variable-length sequences through ``cu_seqlens``.

An empty device tuple makes this provider eligible on every device. On NPU,
the AscendC provider takes precedence under automatic dispatch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from torchturbo.utils.fla_utils import import_fla_causal_conv1d

from ...base import OpImpl, OpImplKind
from ...registry import register_op

if TYPE_CHECKING:
    from torch import Tensor


class _PackedParams(Protocol):
    """Packed sequence metadata consumed by the FLA provider."""

    @property
    def cu_seqlens(self) -> Tensor | None:
        """Return the cumulative sequence lengths, if available."""
        ...


@register_op(
    op_name="causal_conv1d",
    impl_name="fla_causal_conv1d",
    kind=OpImplKind.NATIVE,
    priority=0,
    devices=(),
)
class FlaCausalConv1d(OpImpl):
    """Provide causal convolution through the native FLA implementation."""

    def available(self) -> bool:
        """Check whether a supported FLA implementation is available.

        Returns:
            True if a supported causal convolution callable is available.

        Raises:
            ImportError: If an FLA module has an internal import failure.
        """
        return callable(import_fla_causal_conv1d(optional=True))

    def __call__(
        self,
        x: Tensor,
        weight: Tensor,
        bias: Tensor | None = None,
        *,
        activation: str | None = None,
        initial_state: Tensor | None = None,
        output_final_state: bool = False,
        packed_params: _PackedParams | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor | None]:
        """Apply depthwise causal convolution through FLA.

        Args:
            x: Input tensor.
            weight: Depthwise convolution weights.
            bias: Optional convolution bias.
            activation: Optional activation function name.
            initial_state: Optional initial convolution state.
            output_final_state: Whether to return the final convolution state.
            packed_params: Optional packed sequence metadata.
            **kwargs: Additional dispatcher arguments, including the legacy
                cu_seqlens keyword.

        Returns:
            A tuple containing the output tensor and optional final state.

        Raises:
            ImportError: If FLA is unavailable or an internal import fails.
            ValueError: If both cu_seqlens and packed_params are provided.
        """
        causal_conv1d = import_fla_causal_conv1d()

        # Preserve the legacy dispatcher keyword for existing model callers.
        cu_seqlens = kwargs.pop("cu_seqlens", None)
        if packed_params is not None:
            if cu_seqlens is not None:
                raise ValueError("pass either cu_seqlens or packed_params, not both")
            cu_seqlens = packed_params.cu_seqlens

        y, final_state = causal_conv1d(
            x=x,
            weight=weight,
            bias=bias,
            activation=activation,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
        return y, final_state
