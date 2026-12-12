"""WhatsApp export parser: synthetic chats only (no real conversation text lives in the repo)."""

from uki.core.errors import ErrorCode
from uki.core.schema import is_valid
from uki.dataset.style import style_examples
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.whatsapp import looks_like_whatsapp, parse_whatsapp, scan

ANDROID = (
    '1/5/26, 09:00 - Aigerim created group "Test"\n'
    "1/5/26, 09:00 - Messages and calls are end-to-end encrypted.\n"
    "1/5/26, 09:01 - Aigerim: Сәлем!\n"
    "1/5/26, 09:02 - Daniyar: Привет, как дела?\nвторая строка\n"
    "1/5/26, 09:03 - Daniyar: <Media omitted>\n"
    "1/5/26, 09:04 - Aigerim: This message was deleted\n"
    "1/5/26, 09:05 - +7 701 000 00 00: https://example.com/x\n"
    "1/5/26, 09:06 - Aigerim: жақсы <This message was edited>\n"
    "1/5/26, 09:07 - Daniyar added Aruzhan.\n"
)


def _ctx(owner: str | None = "Aigerim") -> ImportContext:
    return ImportContext(owner_id=owner, source_uri="file:///wa.txt")


def test_android_basic() -> None:
    res = parse_whatsapp(ANDROID, _ctx())
    assert [r.text for r in res.records] == ["Сәлем!", "Привет, как дела?\nвторая строка", "жақсы"]
    assert [r.author.role for r in res.records] == ["user", "other", "user"]  # URL-only message dropped
    assert res.records[0].ts == "2026-01-05T09:01:00"
    assert all(is_valid("record.v1", r.to_dict()) for r in res.records)


def test_census_counts_skipped_lines() -> None:
    _, census = scan(ANDROID)
    assert census["service"] == 3 and census["media"] == 1 and census["deleted"] == 1 and census["edited"] == 1
    assert census["text"] == 4


def test_owner_never_guessed() -> None:
    res = parse_whatsapp(ANDROID, _ctx(None))
    assert {r.author.role for r in res.records} == {"unknown"}
    assert style_examples(res.records) == []


def test_day_first_is_detected_from_the_whole_file() -> None:
    text = "13/05/2026, 10:00 - A: раз\n02/06/2026, 10:00 - B: два\n"
    recs = parse_whatsapp(text, _ctx()).records
    assert [r.ts[:10] for r in recs] == ["2026-05-13", "2026-06-02"]


def test_ios_brackets_am_pm_and_invisible_marks() -> None:
    text = "‎[05/01/2026, 9:15:30 PM] Aigerim: ⁨Daniyar⁩ привет\n[05/01/2026, 9:16:00 PM] Daniyar: ок\n"
    recs = parse_whatsapp(text, _ctx()).records
    assert recs[0].ts == "2026-05-01T21:15:30"  # month-first by default for "/"; 05/01 is ambiguous
    assert recs[0].text == "Daniyar привет"


def test_dispatch_sniffs_txt_and_leaves_plain_notes_alone() -> None:
    res = import_bytes("chat.txt", ANDROID.encode(), _ctx())
    assert res.records and res.records[0].source.type == "whatsapp"
    note = import_bytes("note.txt", "просто заметка\nвторая строка".encode(), _ctx())
    assert note.records[0].source.type == "txt"
    assert not looks_like_whatsapp("просто заметка")


def test_garbage_is_a_parse_issue_not_a_crash() -> None:
    assert parse_whatsapp("no header here", _ctx()).issues[0].code is ErrorCode.E_PARSE_FAILED


def test_style_stream_uses_whatsapp_chats() -> None:
    recs = parse_whatsapp(ANDROID, _ctx()).records
    ex = style_examples(recs)
    assert ex and ex[0].conversation.startswith("wa:")
    assert ex[0].messages[-1].train and ex[0].messages[-1].role == "assistant"
