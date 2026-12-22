"""Engine-managed optimizers and their shared runtime APIs."""

from .muon import (
    AttentionPerHeadComputeView,
    BatchedMatrixComputeView,
    collect_module_muon_specs,
    ExcludeFromMuon,
    ExpertDownComputeView,
    ExpertUpComputeView,
    MuonBucket,
    MuonParameterOverride,
    MuonParameterSpec,
    MuonPlan,
    MuonRecipe,
    MuonSpecProvider,
    Owned,
)
from .container import OptimizersContainer
from .expert_bias import (
    ExpertBiasCollectives,
    ExpertBiasController,
    ExpertBiasRouter,
    install_expert_bias,
)
from .qk_clip import MLAQKClipSpec, QKClipPlan, QKClipSpec
from .plan import (
    OptimizerClassPlan,
    OptimizerPlan,
    OptimizerRecipe,
    ParamGroup,
)

__all__ = [
    "AttentionPerHeadComputeView",
    "ExpertBiasCollectives",
    "ExpertBiasController",
    "ExpertBiasRouter",
    "BatchedMatrixComputeView",
    "collect_module_muon_specs",
    "ExcludeFromMuon",
    "ExpertDownComputeView",
    "ExpertUpComputeView",
    "MLAQKClipSpec",
    "MuonBucket",
    "MuonParameterOverride",
    "MuonParameterSpec",
    "MuonPlan",
    "MuonRecipe",
    "MuonSpecProvider",
    "Owned",
    "install_expert_bias",
    "OptimizerClassPlan",
    "OptimizerPlan",
    "OptimizerRecipe",
    "OptimizersContainer",
    "ParamGroup",
    "QKClipPlan",
    "QKClipSpec",
]
