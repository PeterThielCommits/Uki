"""`$` matches before a trailing newline in Python (and in jsonschema, which uses re.search): ids, keys and
patterns must be anchored with `\\Z` so 'rec_...\\n' is not a valid id."""

import pytest

from uki.core.errors import ErrorCode, UkiError


@pytest.mark.parametrize(("schema", "path", "value"), [
    ("record.v1", ("properties", "id"), "rec_0123456789abcdef\n"),
    ("record.v1", ("properties", "ts"), "2026-01-01T00:00:00Z\n"),
    ("training_example.v1", ("properties", "id"), "ex_0123456789abcdef\n"),
    ("adapter_header.v1", ("properties", "adapter_id"), "a1\n"),
])  # fmt: skip
def test_schema_patterns_reject_trailing_newline(schema: str, path: tuple[str, ...], value: str) -> None:
    from uki.core.schema import is_valid_at

    assert is_valid_at(schema, path, value.rstrip("\n"))
    assert not is_valid_at(schema, path, value)


def test_error_detail_key_rejects_trailing_newline() -> None:
    with pytest.raises(TypeError):
        UkiError(ErrorCode.E_PARSE_FAILED, {"chars\n": 1})


