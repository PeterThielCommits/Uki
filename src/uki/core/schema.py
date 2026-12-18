"""JSON Schema validation against schemas/*.json (single source of truth, Appendix A)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from uki.core.errors import ErrorCode, UkiError

_PACKAGE = Path(__file__).resolve().parents[1]
SCHEMA_DIR = _PACKAGE / "schemas"
if not SCHEMA_DIR.is_dir():  # editable install from src/uki
    SCHEMA_DIR = _PACKAGE.parents[1] / "schemas"


@lru_cache(maxsize=16)
def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate(name: str, obj: Any) -> None:
    errors = list(_validator(name).iter_errors(obj))
    if errors:
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": len(errors)})


def is_valid(name: str, obj: Any) -> bool:
    return not any(True for _ in _validator(name).iter_errors(obj))


@lru_cache(maxsize=32)
def _sub_validator(name: str, path: tuple[str, ...]) -> Draft202012Validator:
    node: Any = _validator(name).schema
    for key in path:
        node = node[key]
    return Draft202012Validator(node)


def is_valid_at(name: str, path: tuple[str, ...], obj: Any) -> bool:
    """Validate `obj` against the sub-schema at `path` (e.g. one array item) — for streaming producers."""
    return not any(True for _ in _sub_validator(name, path).iter_errors(obj))
