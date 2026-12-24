"""Register DeepSeek V4.1 non-thinking text conversations with LLaMA-Factory."""


def register() -> None:
    from llamafactory.data.formatter import EmptyFormatter, StringFormatter
    from llamafactory.data.template import TEMPLATES, register_template

    if "deepseek_v41" not in TEMPLATES:
        register_template(
            name="deepseek_v41",
            format_prefix=EmptyFormatter(slots=[{"bos_token"}]),
            format_system=StringFormatter(slots=["<｜System｜>{{content}}"]),
            format_user=StringFormatter(slots=["<｜User｜>{{content}}<｜Assistant｜></think>"]),
            enable_thinking=False,
        )
