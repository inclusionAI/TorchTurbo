"""Use the shared Bailing chat format with the dedicated Ling model type."""

TEMPLATE_TYPE = "bailing_moe_v3_vl"


def register() -> None:
    """Bind the Bailing template without changing the Ling loader."""
    from swift.model.model_meta import MODEL_MAPPING

    meta = MODEL_MAPPING["turbo_ling3_3_flash"]
    meta.template = TEMPLATE_TYPE
    meta.model_groups[0].template = TEMPLATE_TYPE
    meta.candidate_templates = [TEMPLATE_TYPE]
