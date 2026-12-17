"""Register DeepSeek V4.1 non-thinking text conversations with ms-swift."""


def register() -> None:
    from swift.template import TemplateMeta, register_template

    register_template(
        TemplateMeta(
            "deepseek_v41",
            prefix=[["bos_token_id"]],
            system_prefix=[["bos_token_id"], "<｜System｜>{{SYSTEM}}"],
            prompt=["<｜User｜>{{QUERY}}<｜Assistant｜></think>"],
            chat_sep=[["eos_token_id"]],
        ),
        exist_ok=True,
    )
