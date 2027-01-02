from swift.model.model_meta import MODEL_MAPPING


def register() -> None:
    MODEL_MAPPING["turbo_example"].tags.append("example_hook")
