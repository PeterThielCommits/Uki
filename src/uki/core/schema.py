"""JSON Schema validation against schemas/*.json (single source of truth, Appendix A)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from uki.core.errors import ErrorCode, UkiError

SCHEMA_DIR = Path(__file__).resolve().parents[3] / "schemas"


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
