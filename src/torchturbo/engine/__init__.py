"""torchturbo engine package.

Structure::

    engine/
    ├── __init__.py          # this file — public exports
    ├── args.py              # TorchTurboArgs CLI definitions
    ├── config.py            # EngineConfig + common configs
    ├── core.py              # TorchTurboEngine facade
    ├── expert_bias.py       # Router load-feedback controller
    ├── loss_normalization.py  # Engine-level loss normalization helpers
    ├── backend_registry.py  # register_backend / get_backend
    └── backends/
        ├── __init__.py      # imports all built-in backends
        ├── base.py          # BaseBackend ABC
        └── fsdp2/
            ├── __init__.py
            ├── config.py    # FSDPConfig, ShardingStrategy
            └── backend.py   # FSDP2Backend
"""

# Import backends first so they auto-register
from . import backends  # noqa: F401
from .args import (
    TorchTurboArgs,
    get_torchturbo_args,
    parse_torchturbo_args,
    set_torchturbo_args,
    string_to_bool,
)
from .backend_registry import get_available_backends, get_backend, register_backend
from .backends.fsdp2 import (
    CPUOffloadConfig,
    CPUOffloadMode,
    FSDP2Backend,
    FSDPConfig,
)
from .backends.base import BaseBackend, BaseCheckpointManager
from .checkpoint import CheckpointFormat, ComponentStatus
from .collectives import ProcessGroupCollectives
from .config import (
    ActivationCheckpointingConfig,
    CheckpointConfig,
    CommConfig,
    DistributedBackend,
    DSparkTrainingConfig,
    EngineConfig,
    FreezePolicy,
    LossChunkConfig,
    MixedPrecisionPolicy,
    MoEConfig,
    MTPConfig,
    MuonOptimizerConfig,
    OpsConfig,
    OptimizerBucketPolicy,
    OptimizerConfig,
    ParameterGroup,
    QKClipConfig,
    RuntimeConfig,
    build_from_args,
)
from .core import TorchTurboEngine
from .distributed import init_process_group_if_needed
from .expert_bias import (
    ExpertBiasCollectives,
    ExpertBiasController,
    ExpertBiasRouter,
    prepare_expert_bias_controller,
)
from .metrics import MetricTracker
from .model_fqn import ModelFQNMap, build_model_fqn_map
from .optimizers import (
    MuonPlan,
    MuonRecipe,
    OptimizerClassPlan,
    OptimizerPlan,
    OptimizerRecipe,
)
from .plugins import (
    DatasetPlugin,
    OpPlugin,
    Plugin,
    PluginConsumer,
    PluginManager,
    DatasetPrepareContext,
    register_plugin,
)


__all__ = [
    # EngineConfig construction.
    "build_from_args",
    # CLI args
    "TorchTurboArgs",
    "get_torchturbo_args",
    "parse_torchturbo_args",
    "set_torchturbo_args",
    "string_to_bool",
    # Common config
    "ActivationCheckpointingConfig",
    "CheckpointConfig",
    "CommConfig",
    "CPUOffloadConfig",
    "CPUOffloadMode",
    "DistributedBackend",
    "DSparkTrainingConfig",
    "EngineConfig",
    "FreezePolicy",
    "ExpertBiasCollectives",
    "ExpertBiasController",
    "ExpertBiasRouter",
    "prepare_expert_bias_controller",
    "LossChunkConfig",
    "MixedPrecisionPolicy",
    "MetricTracker",
    "ModelFQNMap",
    "MoEConfig",
    "MTPConfig",
    "MuonOptimizerConfig",
    "OpsConfig",
    "OptimizerBucketPolicy",
    "OptimizerConfig",
    "ParameterGroup",
    "QKClipConfig",
    "RuntimeConfig",
    # Engine
    "BaseBackend",
    "BaseCheckpointManager",
    "ComponentStatus",
    "CheckpointFormat",
    "ProcessGroupCollectives",
    "FSDP2Backend",
    "FSDPConfig",
    # Optimizers
    "MuonPlan",
    "MuonRecipe",
    "OptimizerClassPlan",
    "OptimizerPlan",
    "OptimizerRecipe",
    # Backend registry
    "get_available_backends",
    "get_backend",
    "register_backend",
    "build_model_fqn_map",
    # Distributed
    "init_process_group_if_needed",
    # Plugins
    "DatasetPlugin",
    "OpPlugin",
    "Plugin",
    "PluginConsumer",
    "PluginManager",
    "DatasetPrepareContext",
    "register_plugin",
]
