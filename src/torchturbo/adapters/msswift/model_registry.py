"""Register turbo models and trainers into swift's native registries.

Populate swift's own extension dicts (no monkey-patching of swift internals):

* :data:`swift.model.MODEL_MAPPING` — one ``ModelMeta`` per turbo model, each
  using :class:`TurboModelLoader` (cross-stage; every stage reuses the same
  model loaders).
* :data:`swift.trainers.TrainerFactory.TRAINER_MAPPING` — the turbo trainer
  dotted paths contributed by each registered stage spec
  (:mod:`torchturbo.adapters.msswift.stages`).

Users pick a turbo model with ``--model_type turbo_<name>``; we deliberately do
not set ``architectures``, so swift's auto-detection never collides with its
per-vendor registrations.
"""

from __future__ import annotations

from collections.abc import Sequence
import importlib.util

from ...logging import get_logger
from ...models import registry

logger = get_logger(__name__)


def register_turbo_models_to_swift(
    specs: Sequence[registry.TurboModelSpec] | None = None,
) -> None:
    """Register the given model specs (or all registered models) into Swift's MODEL_MAPPING."""
    from swift.model import Model, ModelGroup, ModelMeta, register_model
    from swift.model.model_meta import MODEL_MAPPING

    from .loader import get_turbo_model_loader

    spec_list = (
        list(registry.get_all_model_specs().values())
        if specs is None
        else list(specs)
    )
    for spec in spec_list:
        model_type = f"turbo_{spec.name}"

        # Inherit the *native* swift ModelMeta for this model where possible, so
        # turbo's ``turbo_<name>`` registration keeps swift's own per-model
        # conventions (template, requires, tags, is_multimodal, ...) AND — most
        # importantly — the native loader chain. The native loader's
        # ``get_processor`` carries side effects that matter for data
        # preprocessing (e.g. qwen2_vl/qwen3_vl ``patch_qwen_vl_utils`` reading
        # IMAGE_MAX_TOKEN_NUM / VIDEO_MAX_TOKEN_NUM env onto
        # ``qwen_vl_utils.vision_process``). Replacing the loader wholesale (as
        # turbo used to) severed that chain: the env was never read and every
        # image/video was tokenized at the large default caps, changing the
        # ``--max_length`` filter row count vs the native path. We instead hand
        # the native loader class to ``TurboModelLoader``, which delegates
        # ``get_processor`` (and the rest) to it and only overrides ``get_model``
        # with the turbo engine. See ``loader.py``.
        native_meta = MODEL_MAPPING.get(spec.model_type)
        template = native_meta.template if native_meta else None
        meta = ModelMeta(
            model_type=model_type,
            model_groups=[ModelGroup([Model()], template=template)],
            loader=get_turbo_model_loader(native_meta.loader if native_meta else None),
            template=template,
            architectures=[],
            is_multimodal=spec.is_multimodal,
            requires=list(native_meta.requires) if native_meta else [],
            tags=list(native_meta.tags) if native_meta else [],
            task_type=native_meta.task_type if native_meta else "causal_lm",
        )
        register_model(meta)

    # Run swift_template hooks in a second pass so hooks can reference other registered turbo models.
    for _, module_path in registry.iter_model_module_paths("swift_template", spec_list):
        if importlib.util.find_spec(module_path) is None:
            continue
        integration = importlib.import_module(module_path)
        register = vars(integration).get("register")
        if register is not None:
            register()

    logger.info_rank0("Registered %d turbo models into swift MODEL_MAPPING", len(spec_list))


def register_turbo_trainers_to_swift() -> None:
    """Register the turbo trainers into swift (keyed by task/rlhf type)."""
    from swift.trainers import TrainerFactory

    from .stages import TURBO_TRAINERS

    registered = []
    for task_type, dotted in TURBO_TRAINERS.items():
        TrainerFactory.TRAINER_MAPPING[task_type] = dotted
        registered.append(task_type)
    logger.info_rank0("Registered turbo trainers into TrainerFactory: %s", registered)
