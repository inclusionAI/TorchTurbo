"""Track LF template registration without requiring LlamaFactory."""

calls = 0


def register() -> None:
    global calls
    calls += 1
