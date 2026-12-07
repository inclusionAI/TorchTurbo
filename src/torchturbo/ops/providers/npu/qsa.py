from torchturbo.runtime import TurboDevice

from ...base import OpImplKind
from ...qsa import FlashQsaAttention
from ...registry import register_op


@register_op(
    op_name="qsa_attention",
    impl_name="npu_flash_qsa_attention",
    kind=OpImplKind.CUSTOM,
    priority=100,
    devices=(TurboDevice.NPU,),
)
class NpuFlashQsaAttention(FlashQsaAttention):
    pass
