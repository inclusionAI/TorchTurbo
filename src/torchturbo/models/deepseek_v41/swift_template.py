"""Register DeepSeek V4.1 non-thinking text conversations with ms-swift."""

TEMPLATE_TYPE = "deepseek_v41"


def register() -> None:
    from swift.model.model_meta import MODEL_MAPPING
    from swift.template import TemplateMeta, register_template

    register_template(
        TemplateMeta(
            TEMPLATE_TYPE,
            prefix=[["bos_token_id"]],
            system_prefix=[["bos_token_id"], "<｜System｜>{{SYSTEM}}"],
            prompt=["<｜User｜>{{QUERY}}<｜Assistant｜></think>"],
            chat_sep=[["eos_token_id"]],
        ),
        exist_ok=True,
    )

    turbo_meta = MODEL_MAPPING.get("turbo_deepseek_v41")
    if turbo_meta is not None:
        turbo_meta.template = TEMPLATE_TYPE
        turbo_meta.model_groups[0].template = TEMPLATE_TYPE
        # Swift computes candidate_templates only when it creates ModelMeta.
        turbo_meta.candidate_templates = [TEMPLATE_TYPE]
