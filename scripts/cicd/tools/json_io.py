"""JSON serialization, decoding, and atomic file IO for CI artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import types
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from functools import cache
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints


class JsonDecodeError(ValueError):
    """Raised when JSON cannot be decoded into the requested contract type."""


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_digest(value: object) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode()).hexdigest()


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path: str) -> list[str]:
    if path == "-":
        return sys.stdin.read().splitlines()
    return Path(path).read_text(encoding="utf-8").splitlines()


def write_json(path: Path, value: object) -> None:
    """Write JSON atomically so readers never observe a partial artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary_path.chmod(0o644)
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_json_output(path: str, value: object, *, emit_stdout: bool = True) -> None:
    if path:
        write_json(Path(path), value)
    elif emit_stdout:
        print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2))


def append_github_output(values: Mapping[str, object], path: str = "") -> None:
    path = path or os.environ.get("GITHUB_OUTPUT", "")
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as output:
        for key, value in values.items():
            output.write(f"{key}={value}\n")


def decode(cls: type, value: object, path: str = "value") -> Any:
    return _decode(cls, value, path)


def _fail(path: str, message: str) -> None:
    raise JsonDecodeError(f"{path} {message}")


@cache
def _hints(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


def _decode(tp: Any, value: Any, path: str) -> Any:
    scalar = {str: "a string", int: "an integer", bool: "a boolean"}
    if tp in scalar:
        valid = isinstance(value, tp) and not (tp is int and isinstance(value, bool))
        if not valid:
            _fail(path, f"must be {scalar[tp]}")
        return value
    origin, args = get_origin(tp), get_args(tp)
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        for candidate in (item for item in args if item is not type(None)):
            try:
                return _decode(candidate, value, path)
            except (JsonDecodeError, TypeError, ValueError):
                continue
        _fail(path, "has an invalid value")
    if origin is tuple:
        if not isinstance(value, list):
            _fail(path, "must be a list")
        item_type = args[0] if args else Any
        return tuple(_decode(item_type, item, f"{path}[{index}]")
                     for index, item in enumerate(value))
    if origin is dict:
        if not isinstance(value, dict):
            _fail(path, "must be a mapping")
        return value
    if isinstance(tp, type) and is_dataclass(tp):
        return _decode_dataclass(tp, value, path)
    return value


def _decode_dataclass(cls: type, value: Any, path: str) -> Any:
    if not isinstance(value, dict):
        _fail(path, "must be a mapping")
    cls_fields = fields(cls)
    allowed = {item.name for item in cls_fields}
    defaults = {
        item.name
        for item in cls_fields
        if item.default is not MISSING or item.default_factory is not MISSING
    }
    missing, unknown = sorted(allowed - set(value) - defaults), sorted(set(value) - allowed)
    if missing:
        _fail(path, f"is missing fields: {', '.join(missing)}")
    if unknown:
        _fail(path, f"has unknown fields: {', '.join(unknown)}")
    hints = _hints(cls)
    try:
        return cls(**{
            item.name: _decode(hints[item.name], value[item.name], f"{path}.{item.name}")
            for item in cls_fields
            if item.name in value
        })
    except (KeyError, TypeError) as exc:
        raise JsonDecodeError(f"{path} cannot be decoded as {cls.__name__}") from exc
