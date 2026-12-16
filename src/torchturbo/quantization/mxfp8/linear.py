"""MXFP8 training with high precision parameter storage."""

from torchao import mxfp8

from torchturbo.engine.config import QuantizationConfig

from ..modules import gradient_options


def make_recipe(config: QuantizationConfig) -> mxfp8.MXFP8LinearConfig:
    return mxfp8.MXFP8LinearConfig(
        quant_format="E4M3",
        block_size=32,
        enable_fsdp_low_precision_all_gather=False,
        quant_mode="jit_quant",
        **gradient_options(config, mxfp8.MXFP8LinearConfig),
    )
