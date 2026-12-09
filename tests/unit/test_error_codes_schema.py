"""The closed list of night abort reasons lives in three places (ErrorCode order, NIGHT_ABORT_REASONS, the report
schema enum). They must not drift apart: an unlisted abort code would make every night report schema-invalid."""

from __future__ import annotations

import json

from uki.core.errors import NIGHT_ABORT_REASONS, ErrorCode
from uki.core.schema import SCHEMA_DIR


def test_abort_reasons_match_the_report_schema_enum() -> None:
    schema = json.loads((SCHEMA_DIR / "night_report.v1.json").read_text(encoding="utf-8"))
    enum = {v for v in schema["properties"]["abort_reason"]["enum"] if v is not None}
    assert {c.value for c in NIGHT_ABORT_REASONS} == enum


def test_library_level_codes_are_not_abort_reasons() -> None:
    for code in (ErrorCode.E_SCHEMA_INVALID, ErrorCode.E_PARSE_FAILED, ErrorCode.E_BUDGET_EXCEEDED):
        assert code not in NIGHT_ABORT_REASONS
