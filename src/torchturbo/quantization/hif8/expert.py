"""Stateless conversion targets for TorchAO's HiFloat8 grouped GEMM."""

from torchturbo.models.modules.moe.experts import GroupedMLP
from torchturbo.models.modules.moe.grouped_gemm import GroupedGemm


def prepare_experts(experts: dict[str, GroupedMLP]) -> set[str]:
    """Expose the GEMM leaves to quantize_ while retaining both packed weights."""
    targets = set()
    for path, module in experts.items():
        for name in ("fc1_linear", "fc2_linear"):
            projection = module.get_submodule(name)
            if projection.grouped_gemm is None:
                projection.grouped_gemm = GroupedGemm()
            targets.add(".".join(filter(None, (path, name, "grouped_gemm"))))
    return targets
