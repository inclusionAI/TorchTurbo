"""Bridge the validated torchao_ascend namespace to the legacy training API."""
from __future__ import annotations
import importlib
import importlib.abc
import sys
from pathlib import Path

_APPLIED = False
REFERENCE_COMMIT = "cbc4b7e0dd95708325322fd7ca4ad9889865eb1f"

def _require_both_gradients(config=None, *, dgrad=None, wgrad=None):
    if config is not None:
        dgrad, wgrad = config.dgrad, config.wgrad
    if dgrad is not True or wgrad is not True:
        raise NotImplementedError(
            "This upstream backend has no independent dgrad/wgrad switches; "
            "the latest-backend experiment requires both enabled.")

class _RejectUnmappedLegacyImport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torchao_npu" or fullname.startswith("torchao_npu."):
            raise ModuleNotFoundError(
                "Legacy module is not mapped to the latest upstream backend: " + fullname)
        return None

def activate() -> None:
    global _APPLIED
    if _APPLIED:
        return
    if any(name == "torchao_npu" or name.startswith("torchao_npu.") for name in sys.modules):
        raise RuntimeError("An old backend was loaded before latest-backend initialization")
    from importlib.util import find_spec
    if find_spec("torchao_ascend") is None:
        return
    import torchao_ascend
    for name in (
        "features.training.hifloat8.config",
        "features.training.hifloat8.hifloat8_gmm",
        "features.training.hifloat8.hifloat8_linear",
        "features.training.hifloat8.hifloat8_tensor",
        "features.training.mxfp8.config",
        "features.training.mxfp8.mx_gmm",
        "features.distributed.pre_quant_weight",
        "features.distributed.post_quant_weight",
        "features.distributed.recompute_phase",
        "ops.npu",
    ):
        importlib.import_module("torchao_ascend." + name)
    for name, module in list(sys.modules.items()):
        if name == "torchao_ascend" or name.startswith("torchao_ascend."):
            sys.modules["torchao_npu" + name[len("torchao_ascend"):]] = module
    sys.meta_path.insert(0, _RejectUnmappedLegacyImport())

    from torchao_ascend.features.training.hifloat8 import HiFloat8LinearConfig, HiFloat8GMMConfig
    from torchao_ascend.features.training.mxfp8 import MXFP8LinearConfig
    import torchturbo.quantization.hif8.linear as hif_linear
    import torchturbo.quantization.hif8.expert as hif_expert
    import torchturbo.quantization.mxfp8.recipe as mx_recipe
    import torchturbo.quantization.mxfp8.linear as mx_linear
    import torchturbo.quantization.mxfp8.expert as mx_expert

    def hif_config(config, cls):
        _require_both_gradients(config)
        return cls(input_dst_type_max=15., weight_dst_type_max=15., grad_dst_type_max=224.)

    def mx_config(*, dgrad, wgrad):
        _require_both_gradients(dgrad=dgrad, wgrad=wgrad)
        return MXFP8LinearConfig(quant_format="E4M3", block_size=32,
            enable_fsdp_low_precision_all_gather=False, quant_mode="jit_quant")

    hif_linear.make_linear_config = lambda config: hif_config(config, HiFloat8LinearConfig)
    hif_expert.make_expert_config = lambda config: hif_config(config, HiFloat8GMMConfig)
    mx_recipe.make_linear_config = mx_config
    mx_linear.make_linear_config = mx_config
    mx_expert.make_linear_config = mx_config

    def mx_grouped(x, weight, counts, *, trans_b: bool, dgrad: bool, wgrad: bool):
        import torch
        from torchao_ascend.features.training.mxfp8.mx_gmm import mx_quant_group_gemm
        policy = mx_config(dgrad=dgrad, wgrad=wgrad)
        offsets = counts.to(device=x.device, dtype=torch.int64, non_blocking=True).cumsum(0)
        kernel_weight = weight.transpose(1, 2) if trans_b else weight
        # Grouped backward quantization consumes cumulative expert boundaries.
        return mx_quant_group_gemm(
            x, kernel_weight, offsets, policy,
            grad_enabled=torch.is_grad_enabled(), group_list_type=0,
        )
    mx_expert.grouped_matmul = mx_grouped
    _APPLIED = True

def provenance() -> dict[str, object]:
    import torchao_ascend
    import torchao
    legacy = {name: getattr(module, "__file__", None)
              for name, module in sys.modules.items()
              if name == "torchao_npu" or name.startswith("torchao_npu.")}
    if any(path and "/torchao_npu_torchturbo/" in path for path in legacy.values()):
        raise RuntimeError("Old backend source leaked into latest-backend process")
    return dict(reference_commit=REFERENCE_COMMIT, backend_file=torchao_ascend.__file__,
                torchao_file=torchao.__file__, legacy_aliases=legacy,
                mxfp8_group_metadata="cumulative_offsets",
                independent_gradient_switches_supported=False,
                independent_gradient_switch_policy="reject_disabled_switches")
