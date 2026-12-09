"""Record.ts is parsed downstream (style sessions, ordering): it must be validated where records are built."""

from __future__ import annotations

import json

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.core.types import Author, Lang, Record, Source
from uki.dataset.style import style_examples
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes


def _rec(ts: str) -> Record:
    return Record(
        id="rec_" + "0" * 16,
        source=Source("txt", "u" * 16),
        author=Author("user"),
        ts=ts,
        lang=Lang("ru", "cyrl"),
        text="x",
    )


@pytest.mark.parametrize(
    "ts",
    ["2026-01-01T00:00:00Z", "2026-01-01T05:00:00+05:00", "2026-01-01T00:00:00.250Z", "2026-01-01T00:00:00"],
)
def test_valid_timestamps_are_accepted(ts: str) -> None:
    assert _rec(ts).ts == ts


@pytest.mark.parametrize(
    "ts",
    ["", "x" * 19 + "Z", "2026-13-01T00:00:00Z", "2026-02-30T00:00:00Z", "2026-01-01", "yesterday", "1" * 400],
)
def test_invalid_timestamps_are_rejected(ts: str) -> None:
    with pytest.raises(UkiError) as err:
        _rec(ts)
    assert err.value.code is ErrorCode.E_SCHEMA_INVALID


def test_malformed_telegram_date_does_not_poison_the_dataset() -> None:
    """A 19-character garbage `date` became ts 'xxxxxxxxxxxxxxxxxxxZ' and crashed style_examples with ValueError."""
    base = {"type": "message", "id": 1, "from_id": "user1", "text": "привет"}
    msgs = [
        {**base, "date": "x" * 19},
        {**base, "id": 2, "from_id": "other", "text": "второе", "date_unixtime": "1700000001"},
        {**base, "id": 3, "text": "третье", "date_unixtime": "1700000002"},
    ]
    res = import_bytes("result.json", json.dumps({"id": 1, "messages": msgs}).encode(), ImportContext("user1", "x"))
    assert len(res.records) == 3 and not res.issues
    assert res.records[0].ts == "1970-01-01T00:00:00Z"
    style_examples(res.records)  # must not raise


def test_telegram_local_date_without_unixtime_is_kept() -> None:
    msg = {"type": "message", "id": 1, "from_id": "u", "text": "hi", "date": "2023-11-14T22:13:20"}
    res = import_bytes("result.json", json.dumps({"id": 1, "messages": [msg]}).encode(), ImportContext("u", "x"))
    assert res.records[0].ts == "2023-11-14T22:13:20Z"
