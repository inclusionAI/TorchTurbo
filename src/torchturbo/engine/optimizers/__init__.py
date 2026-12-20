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
    ExpertBiasCommunication,
    ExpertBiasController,
    ExpertBiasRouter,
    install_expert_bias_finalizer,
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
    "ExpertBiasCommunication",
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
    "install_expert_bias_finalizer",
    "OptimizerClassPlan",
    "OptimizerPlan",
    "OptimizerRecipe",
    "OptimizersContainer",
    "ParamGroup",
    "QKClipPlan",
    "QKClipSpec",
]
