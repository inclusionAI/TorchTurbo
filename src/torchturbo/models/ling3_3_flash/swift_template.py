"""Use the shared Bailing chat format with the dedicated Ling model type."""

from ...adapters.msswift.loader import TurboModelLoader
from .configuration_ling3_3_flash import Ling33FlashConfig, resolve_ling_config

TEMPLATE_TYPE = "bailing_moe_v3_vl"


class Ling33FlashLoader(TurboModelLoader):
    def get_config(self, model_dir: str) -> Ling33FlashConfig:
        config = resolve_ling_config(super().get_config(model_dir))
        if not isinstance(config, Ling33FlashConfig):
            raise TypeError("turbo_ling3_3_flash requires a Ling 3.3 Flash checkpoint")
        return config


def register() -> None:
    """Bind the Ling loader and the shared Bailing template."""
    from swift.model.model_meta import MODEL_MAPPING

    meta = MODEL_MAPPING["turbo_ling3_3_flash"]
    meta.loader = Ling33FlashLoader
    meta.template = TEMPLATE_TYPE
    meta.model_groups[0].template = TEMPLATE_TYPE
    meta.candidate_templates = [TEMPLATE_TYPE]
