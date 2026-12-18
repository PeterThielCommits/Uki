"""Telegram export: full-export sections, owner id forms, robustness of the message walk."""

import json

from uki.core.errors import ErrorCode
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.telegram import flatten_text, is_owner

CTX = ImportContext(owner_id="user1", source_uri="file:///export/result.json")


def test_left_chats_are_imported(tg_export: dict) -> None:
    full = {"chats": {"list": [tg_export]}, "left_chats": {"list": [{**tg_export, "id": 9}]}}
    res = import_bytes("result.json", json.dumps(full).encode(), CTX)
    assert len(res.records) == 6
    assert {r.source.loc["chat"] for r in res.records} == {"1", "9"}


def test_owner_by_bare_numeric_id(tg_bytes: bytes) -> None:
    res = import_bytes("result.json", tg_bytes, ImportContext(owner_id="1", source_uri="x"))
    assert [r.author.role for r in res.records] == ["user", "other", "user"]


def test_is_owner_forms() -> None:
    assert is_owner("user42", "42") and is_owner("user42", "user42") and is_owner("42", "user42")
    assert not is_owner("user42", "4") and not is_owner("channel42", "42") and not is_owner("", "42")
    assert not is_owner("user42", None) and not is_owner("user42", "")
    assert not is_owner("userabc", "abc")  # only a numeric tail is a Telegram user id


def test_flatten_text_variants() -> None:
    assert flatten_text(["a", {"type": "bold", "text": "b"}, {"type": "x"}, 3]) == "ab"
    assert flatten_text(None) == "" and flatten_text(5) == ""


def test_unreadable_date_falls_back_to_epoch() -> None:
    chat = {"id": 1, "messages": [{"id": 1, "type": "message", "date": "garbage", "from_id": "user1", "text": "hi"}]}
    (rec,) = import_bytes("result.json", json.dumps(chat).encode(), CTX).records
    assert rec.ts == "1970-01-01T00:00:00Z"


def test_chat_over_message_limit_is_skipped_others_kept(tg_export: dict) -> None:
    from uki.ingest.limits import Limits

    big = {**tg_export, "id": 2, "messages": tg_export["messages"] * 3}
    full = {"chats": {"list": [tg_export, big]}}
    res = import_bytes("result.json", json.dumps(full).encode(), CTX, Limits(max_messages=10))
    assert len(res.records) == 3
    assert [i.code for i in res.issues] == [ErrorCode.E_FILE_TOO_LARGE]


def test_json_without_chats_is_a_parse_failure() -> None:
    res = import_bytes("result.json", b'{"about": "x"}', CTX)
    assert res.issues[0].code is ErrorCode.E_PARSE_FAILED


def test_numeric_unix_timestamp_and_platform_range_error_are_local_to_message() -> None:
    base = {"type": "message", "text": "ok", "from_id": "user1"}
    messages = [{**base, "id": i, "date_unixtime": ts} for i, ts in enumerate([1700000000, "999999999999999999", True])]
    res = import_bytes("result.json", json.dumps({"messages": messages}).encode(), CTX)
    assert [rec.ts for rec in res.records] == ["2023-11-14T22:13:20Z", "1970-01-01T00:00:00Z"]
    assert [i.index for i in res.issues] == [1]
