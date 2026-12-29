"""Map runtime MoE settings onto module ``MoEConfig`` kwargs."""

import dataclasses

from .moe_config import MoEConfig


def get_base_moe_config(runtime_moe_config, **model_kwargs) -> dict:
    """Keyword arguments for the module ``MoEConfig``.

    Args:
        runtime_moe_config: Runtime MoE config section provided by the
            engine (``EngineConfig.moe``). Every field maps onto the
            ``moe_``-prefixed ``MoEConfig`` field, so adding a runtime MoE
            option requires no per-model plumbing.
        **model_kwargs: Fixed model parameters that each model derives from
            its own config, such as architecture and router behavior.
            Mapping them onto ``MoEConfig`` fields is the model's
            responsibility.
    """
    module_fields = {field.name for field in dataclasses.fields(MoEConfig)}
    kwargs = {}
    for field in dataclasses.fields(runtime_moe_config):
        name = f"moe_{field.name}"
        if name not in module_fields:
            raise ValueError(
                f"Runtime moe config field '{field.name}' has no MoEConfig "
                f"field '{name}'."
            )
        kwargs[name] = getattr(runtime_moe_config, field.name)
    kwargs.update(model_kwargs)
    return kwargs
