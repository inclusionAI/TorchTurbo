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

import importlib

from ...logging import get_logger
from ...models.registry import get_all_model_specs, get_model_spec  # re-exported for tests

logger = get_logger(__name__)


def register_plugin_models_to_swift(plugin_entries: list[str] | None) -> None:
    """Consume ``--tt_plugin`` model plugins before swift parses its arguments.

    swift resolves ``--model_type`` against its ``MODEL_MAPPING`` while parsing
    arguments (``SwiftPipeline.__init__`` → ``ModelArguments.__post_init__``),
    which runs before ``TorchTurboEngine`` exists and therefore before the
    engine consumes model plugins in ``core.py``.  A launcher that supports
    plugin-contributed models must install those entries first.  The engine's
    later consume/re-register pass is a no-op: descriptors are identical and
    the integration callback is idempotent.
    """
    if not plugin_entries:
        return

    from ...engine.plugins import PluginManager
    from ...models.registry import ModelPluginConsumer

    PluginManager.get_or_create(list(plugin_entries)).consume(
        ModelPluginConsumer(), strict=True
    )
    register_turbo_models_to_swift()


def register_turbo_models_to_swift() -> None:
    """Install one ``turbo_<name>`` entry per registered model spec.

    This runs both when the adapter activates (builtin models, before plugins
    are consumed) and again from ``TurboEnginePipelineMixin.__init__`` (after
    the engine has consumed model plugins). The second pass must only add the
    plugin-contributed entries, so already-installed ``turbo_<name>`` metadata
    is left untouched.
    """
    from swift.model import Model, ModelGroup, ModelMeta, register_model
    from swift.model.model_meta import MODEL_MAPPING

    from .loader import get_turbo_model_loader

    for name, spec in get_all_model_specs().items():
        model_type = f"turbo_{name}"
        if model_type in MODEL_MAPPING:
            # The entry was installed by the adapter's activation. Re-run the
            # integration callback anyway: a failed import/registration at
            # activation time must get another chance before swift resolves
            # templates (the callback is expected to be idempotent).
            _register_model_integration(spec, protocol="msswift")
            continue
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
        native_loader_cls = getattr(native_meta, "loader", None) if native_meta else None
        metadata = dict(spec.metadata)
        native_template = getattr(native_meta, "template", None)
        template = metadata.get("swift_template", native_template)
        requires = list(getattr(native_meta, "requires", []) if native_meta else [])
        requires.extend(metadata.get("swift_requires", []))
        tags = list(getattr(native_meta, "tags", []) if native_meta else [])
        tags.extend(metadata.get("swift_tags", []))
        task_type = metadata.get("swift_task_type", None)
        if task_type is None:
            task_type = getattr(native_meta, "task_type", "causal_lm") if native_meta else "causal_lm"

        loader_cls = get_turbo_model_loader(native_loader_cls)
        meta = ModelMeta(
            model_type=model_type,
            model_groups=[ModelGroup([Model()], template=template)]
            if template is not None else ModelGroup([Model()]),
            loader=loader_cls,
            template=template,
            architectures=[],
            is_multimodal=spec.modality == "vlm",
            requires=requires,
            tags=tags,
            task_type=task_type,
        )
        register_model(meta, exist_ok=True)

        # Optional per-model integration module declared by the model spec.
        # No path is imported unless metadata is present.
        _register_model_integration(spec, protocol="msswift")

    logger.info_rank0("Registered %d turbo models into swift MODEL_MAPPING", len(get_all_model_specs()))


def _register_model_integration(spec, *, protocol: str) -> None:
    """Run optional model-owned framework registration without loading model code."""
    module_path = spec.integrations.get(protocol)
    if module_path is None:
        return

    try:
        mod = importlib.import_module(module_path)
    except ImportError:
        return
    except Exception:
        logger.debug_rank0("swift integration failed for %r", spec.name, exc_info=True)
        return

    try:
        if hasattr(mod, "get_patches"):
            # msswift's registry wiring does not have a BaseAdapter-local patch host
            # here today. Keep the callback available while ignoring an object that
            # cannot be applied until the adapter exposes a patch seam.
            patches = mod.get_patches()
            logger.debug_rank0(
                "swift integration %r supplied %d patch(es)", spec.name,
                len(list(patches)),
            )
        if hasattr(mod, "register"):
            mod.register()
    except Exception:
        logger.debug_rank0(
            "swift integration callback failed for %r", spec.name, exc_info=True
        )


def register_turbo_trainers_to_swift() -> None:
    """Register the turbo trainers into swift (keyed by task/rlhf type)."""
    from swift.trainers import TrainerFactory

    from .stages import TURBO_TRAINERS

    registered = []
    for task_type, dotted in TURBO_TRAINERS.items():
        TrainerFactory.TRAINER_MAPPING[task_type] = dotted
        registered.append(task_type)
    logger.info_rank0("Registered turbo trainers into TrainerFactory: %s", registered)
