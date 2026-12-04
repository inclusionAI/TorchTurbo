"""Load Qwen4 processor assets with their optional grammar dependency."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from threading import RLock

from swift.model.models.qwen import Qwen3_5MoeLoader
from transformers import PreTrainedConfig, ProcessorMixin, dynamic_module_utils

_import_check_lock = RLock()


def _has_required_xgrammar_import(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Qwen4Tokenizer":
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == "init_xgrammar":
                    method.body = []
    return any(
        (isinstance(node, ast.Import) and any(
            alias.name.split(".")[0] == "xgrammar" for alias in node.names
        ))
        or (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and (node.module or "").split(".")[0] == "xgrammar"
        )
        for node in ast.walk(tree)
    )


@contextmanager
def _allow_optional_xgrammar(model_dir: str | os.PathLike) -> Iterator[None]:
    """Skip only the import in Qwen4Tokenizer.init_xgrammar."""
    tokenizer_file = (Path(model_dir) / "tokenization_qwen4.py").resolve()
    with _import_check_lock:
        original = dynamic_module_utils.get_imports

        @wraps(original)
        def get_imports(filename: str | os.PathLike) -> list[str]:
            imports = original(filename)
            if (
                "xgrammar" in imports
                and Path(filename).resolve() == tokenizer_file
                and not _has_required_xgrammar_import(tokenizer_file)
            ):
                return [name for name in imports if name != "xgrammar"]
            return imports

        dynamic_module_utils.get_imports = get_imports
        try:
            yield
        finally:
            if dynamic_module_utils.get_imports is get_imports:
                dynamic_module_utils.get_imports = original


class Qwen4MoeLoader(Qwen3_5MoeLoader):
    """Keep Swift's Qwen VL preprocessing for the Qwen4 processor."""

    def get_processor(self, model_dir: str, config: PreTrainedConfig) -> ProcessorMixin:
        with _allow_optional_xgrammar(model_dir):
            return super().get_processor(model_dir, config)
