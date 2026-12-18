"""WhatsApp export import (.txt / .zip): formats, date order, dropped noise, owner identity, archive safety, limits."""

import io
import zipfile

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.ingest.whatsapp import (
    WaMessage,
    date_order,
    looks_like_whatsapp,
    owner_matcher,
    parse_whatsapp_text,
    parse_whatsapp_zip,
)

CTX = ImportContext(owner_id=None, source_uri="file:///WhatsApp Chat.txt", owner_names=("Айгерим",))
LRM, NNBSP = "\u200e", "\u202f"

ANDROID_RU = """31.12.2025, 21:15 - Сообщения и звонки защищены сквозным шифрованием. Никто не может их прочитать.
31.12.2025, 21:15 - Айгерим: Сәлем! Қалайсың? ә ғ қ ң ө ұ ү һ і
31.12.2025, 21:16 - Ерлан: нормально, ты как?
вторая строка
31.12.2025, 21:17 - Айгерим: <Без медиафайлов>
01.01.2026, 0:01 - Айгерим: С Новым годом 🎉 <Это сообщение было изменено>
01.01.2026, 0:02 - Ерлан: Данное сообщение удалено
01.01.2026, 0:03 - Айгерим изменил(-а) тему с "Работа" на "Работа: 2026"
01.01.2026, 0:04 - Ерлан: null
"""


def _parse(text: str, ctx: ImportContext = CTX, limits: Limits | None = None):
    return parse_whatsapp_text(text, ctx, limits or Limits())


def _valid(res) -> None:
    assert all(is_valid("record.v1", r.to_dict()) for r in res.records)


def test_android_ru_messages_roles_and_noise() -> None:
    res, st = _parse(ANDROID_RU)
    _valid(res)
    assert [r.text for r in res.records] == [
        "Сәлем! Қалайсың? ә ғ қ ң ө ұ ү һ і",  # 0 lost Kazakh letters
        "нормально, ты как?\nвторая строка",  # continuation line joined
        "С Новым годом 🎉",  # "edited" marker cut
    ]
    assert [r.author.role for r in res.records] == ["user", "other", "user"]
    assert [r.ts for r in res.records] == ["2025-12-31T21:15:00", "2025-12-31T21:16:00", "2026-01-01T00:01:00"]
    assert {r.source.type for r in res.records} == {"whatsapp"}
    assert res.records[0].lang.primary == "kk"
    assert (st.system, st.media, st.deleted, st.edited, st.date_order) == (2, 1, 2, 1, "dmy")
    assert res.issues == ()


def test_ios_en_us_12_hour_lrm_and_attachments() -> None:
    text = (
        f"{LRM}[12/31/25, 9:15:07{NNBSP}PM] Aigerim: {LRM}Messages and calls are end-to-end encrypted.\n"
        f"[12/31/25, 9:15:30{NNBSP}PM] Aigerim: hello there\n"
        f"[12/31/25, 9:16:01{NNBSP}PM] +7 701 123 4567: hi\n"
        f"{LRM}[12/31/25, 9:16:40{NNBSP}PM] +7 701 123 4567: {LRM}image omitted\n"
        f"{LRM}[12/31/25, 9:17:00{NNBSP}PM] Aigerim: {LRM}<attached: 00000012-PHOTO-2025-12-31.jpg>\n"
        f"[1/2/26, 12:00:00{NNBSP}AM] Aigerim: midnight\n"
        f"[1/2/26, 12:30:00{NNBSP}PM] Aigerim: noon\n"
    )
    res, st = _parse(text, ImportContext(None, "u", ("aigerim",)))  # display name matched case-insensitively
    _valid(res)
    assert [(r.text, r.author.role, r.ts) for r in res.records] == [
        ("hello there", "user", "2025-12-31T21:15:30"),
        ("hi", "other", "2025-12-31T21:16:01"),
        ("midnight", "user", "2026-01-02T00:00:00"),
        ("noon", "user", "2026-01-02T12:30:00"),
    ]
    assert (st.system, st.media, st.date_order) == (1, 2, "mdy")


def test_ios_ru_bracketed_24h_with_seconds() -> None:
    text = "[05.01.26, 09:01:00] Айгерим: привет\n[05.01.26, 09:02:30] Ерлан: салем\n"
    res, _ = _parse(text)
    assert [r.ts for r in res.records] == ["2026-01-05T09:01:00", "2026-01-05T09:02:30"]


@pytest.mark.parametrize(
    ("line", "ts"),
    [
        ("2025-12-31, 21:15 - Айгерим: x", "2025-12-31T21:15:00"),  # ISO-like locale (year first)
        ("31/12/2025, 21:15 - Айгерим: x", "2025-12-31T21:15:00"),  # en-GB
        ("12/31/25, 9:15 PM - Айгерим: x", "2025-12-31T21:15:00"),  # en-US
        ("31.12.25 21:15 - Айгерим: x", "2025-12-31T21:15:00"),  # no comma
        ("31.12.2025, 21.15 - Айгерим: x", "2025-12-31T21:15:00"),  # dotted time
        ("31.12.2025, 21:15 \u2013 Айгерим: x", "2025-12-31T21:15:00"),  # en dash
        ("12/31/25, 9:15\u202fp.m. - Айгерим: x", "2025-12-31T21:15:00"),  # dotted am/pm after a narrow nbsp
        ("[31.12.2025, 21:15:59] Айгерим: x", "2025-12-31T21:15:59"),
    ],
)
def test_header_variants(line: str, ts: str) -> None:
    res, _ = _parse(f"{line}\n{line}\n")
    assert res.records[0].ts == ts
    assert res.records[0].text == "x"


def _m(d1: int, d2: int, d3: int, hh: int = 10) -> WaMessage:
    return WaMessage(0, (d1, d2, d3), (hh, 0, 0), "a", "b", system=False)


def test_date_order_resolution() -> None:
    assert date_order([_m(2025, 1, 2)], twelve_hour=False) == "ymd"
    assert date_order([_m(1, 2, 25), _m(13, 2, 25)], twelve_hour=True) == "dmy"  # a day > 12 decides
    assert date_order([_m(1, 2, 25), _m(1, 13, 25)], twelve_hour=False) == "mdy"  # a day in second place decides
    # no field > 12: the order whose timeline runs forward wins, whatever the clock style suggests
    assert date_order([_m(2, 1, 25), _m(1, 2, 25)], twelve_hour=True) == "dmy"  # 2 Jan -> 1 Feb (mdy: Feb 1 -> Jan 2)
    assert date_order([_m(1, 2, 25), _m(2, 1, 25)], twelve_hour=False) == "mdy"  # Jan 2 -> Feb 1 (dmy: 1 Feb -> 2 Jan)
    # a true tie: 12-hour exports are US month-first, 24-hour ones day-first
    assert date_order([_m(1, 1, 25)], twelve_hour=True) == "mdy"
    assert date_order([_m(1, 1, 25)], twelve_hour=False) == "dmy"


def test_ambiguous_dates_resolved_by_timeline() -> None:
    text = "01.02.2025, 10:00 - Айгерим: a\n02.02.2025, 10:00 - Ерлан: b\n03.02.2025, 10:00 - Айгерим: c\n"
    res, st = _parse(text)
    assert st.date_order == "dmy"
    assert [r.ts[:10] for r in res.records] == ["2025-02-01", "2025-02-02", "2025-02-03"]


def test_impossible_date_is_an_issue_not_a_crash() -> None:
    res, _ = _parse("31.12.2025, 21:15 - Айгерим: ok\n31.02.2025, 25:99 - Айгерим: bad\n")
    assert [r.text for r in res.records] == ["ok"]
    assert [(i.code, i.index) for i in res.issues] == [(ErrorCode.E_PARSE_FAILED, 1)]


def test_owner_by_phone_digits() -> None:
    text = "31.12.2025, 21:15 - +7 (701) 123-45-67: я\n31.12.2025, 21:16 - Ерлан: ты\n"
    res, _ = _parse(text, ImportContext(None, "u", ("+77011234567",)))
    assert [r.author.role for r in res.records] == ["user", "other"]
    assert "tel:77011234567" in owner_matcher(ImportContext(None, "u", ("+7 701 123 45 67",)))


def test_owner_id_also_counts_as_a_name() -> None:
    res, _ = _parse("31.12.2025, 21:15 - Айгерим: я\n31.12.2025, 21:16 - Ерлан: ты\n", ImportContext("Ерлан", "u"))
    assert [r.author.role for r in res.records] == ["other", "user"]


def test_owner_required_and_owner_absent_reported() -> None:
    res, _ = _parse(ANDROID_RU, ImportContext(None, "u"))
    assert res.records == () and res.issues[0].code is ErrorCode.E_OWNER_UNKNOWN
    res, _ = _parse(ANDROID_RU, ImportContext(None, "u", ("Кто-то другой",)))
    assert res.records and all(r.author.role == "other" for r in res.records)
    assert [i.code for i in res.issues] == [ErrorCode.E_OWNER_UNKNOWN]  # records kept, the miss is visible


def test_author_names_never_stored_in_clear() -> None:
    res, _ = _parse(ANDROID_RU)
    blob = str([r.to_dict() for r in res.records])
    assert "Айгерим" not in blob and "Ерлан" not in blob
    assert len({r.author.id_hash for r in res.records}) == 2


def test_ids_stable_and_unique() -> None:
    a, _ = _parse(ANDROID_RU)
    b, _ = _parse(ANDROID_RU)
    assert [r.id for r in a.records] == [r.id for r in b.records]
    assert len({r.id for r in a.records}) == len(a.records)
    assert len({r.source.loc["chat"] for r in a.records}) == 1


def test_sniffing() -> None:
    assert looks_like_whatsapp(ANDROID_RU)
    assert looks_like_whatsapp("\ufeff\n" + ANDROID_RU)
    assert not looks_like_whatsapp("# Конспект\n31.12.2025, 21:15 - Айгерим: x\n31.12.2025, 21:15 - Айгерим: y")
    assert not looks_like_whatsapp("31.12.2025, 21:15 - одна строка похожа\nа дальше обычный текст")
    assert not looks_like_whatsapp("")


def test_dispatch_sniffs_txt_content_not_the_name() -> None:
    res = import_bytes("0123456789abcdef.txt", ANDROID_RU.encode(), CTX)  # device inbox name: a content hash
    assert {r.source.type for r in res.records} == {"whatsapp"}
    note = import_bytes("note.txt", "Обычная заметка.\nВторая строка.".encode(), CTX)
    assert [r.source.type for r in note.records] == ["txt"]


def test_dispatch_whatsapp_needs_an_owner() -> None:
    res = import_bytes("chat.txt", ANDROID_RU.encode(), ImportContext(None, "u"))
    assert res.records == () and res.issues[0].code is ErrorCode.E_OWNER_UNKNOWN


def test_utf8_bom_and_crlf() -> None:
    blob = ("\ufeff" + ANDROID_RU.replace("\n", "\r\n")).encode("utf-8")
    res = import_bytes("chat.txt", blob, CTX)
    assert [r.text for r in res.records][1] == "нормально, ты как?\nвторая строка"


def test_limits() -> None:
    with pytest.raises(UkiError) as err:
        _parse(ANDROID_RU, limits=Limits(max_chars=100))
    assert err.value.code is ErrorCode.E_BUDGET_EXCEEDED
    res, _ = _parse(ANDROID_RU, limits=Limits(max_messages=3))
    assert res.records == () and res.issues[0].code is ErrorCode.E_FILE_TOO_LARGE
    res = import_bytes("chat.txt", ANDROID_RU.encode(), CTX, Limits(max_chars=100))
    assert res.issues[0].code is ErrorCode.E_BUDGET_EXCEEDED  # the dispatcher turns it into an issue


def test_deadline() -> None:
    with pytest.raises(UkiError) as err:
        _parse(ANDROID_RU, limits=Limits(max_seconds=-1.0))
    assert err.value.code is ErrorCode.E_BUDGET_EXCEEDED


def test_headerless_text_is_a_parse_failure() -> None:
    res, _ = _parse("просто текст без заголовков")
    assert res.issues[0].code is ErrorCode.E_PARSE_FAILED


def test_sender_with_colon_inside_quotes_is_an_event() -> None:
    res, st = _parse('31.12.2025, 21:15 - Айгерим: a\n31.12.2025, 21:16 - Ерлан changed the subject to "Plan: B"\n')
    assert [r.text for r in res.records] == ["a"] and st.system == 1


def test_empty_after_edit_marker_dropped() -> None:
    res, st = _parse("31.12.2025, 21:15 - Айгерим: <This message was edited>\n31.12.2025, 21:16 - Айгерим: ok\n")
    assert [r.text for r in res.records] == ["ok"]
    assert st.media == 1  # a body that is only a bracketed marker is a placeholder


# ---------------------------------------------------------------- zip exports


def _zip(members: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as z:
        for name, blob in members.items():
            z.writestr(name, blob)
    return buf.getvalue()


def test_zip_ios_chat_txt_with_media() -> None:
    blob = _zip({"_chat.txt": ANDROID_RU.encode(), "00000012-PHOTO-2025-12-31.jpg": b"\xff\xd8" + bytes(500)})
    res = import_bytes("export.zip", blob, CTX)
    _valid(res)
    assert len(res.records) == 3


def test_zip_android_named_chat() -> None:
    res = import_bytes("x.zip", _zip({"WhatsApp Chat with Ерлан.txt": ANDROID_RU.encode()}), CTX)
    assert len(res.records) == 3


@pytest.mark.parametrize(
    "members",
    [
        {"readme.txt": "просто текст".encode()},  # no chat inside
        {"a.txt": ANDROID_RU.encode(), "b.txt": ANDROID_RU.encode()},  # two candidate chats: refuse to pick
        {"photo.jpg": b"\xff\xd8"},
    ],
)
def test_zip_without_a_single_chat_is_unsupported(members: dict[str, bytes]) -> None:
    res = import_bytes("x.zip", _zip(members), CTX)
    assert res.records == () and res.issues[0].code is ErrorCode.E_UNSUPPORTED


def test_zip_traversal_and_entry_count_rejected() -> None:
    res = import_bytes("x.zip", _zip({"../_chat.txt": ANDROID_RU.encode()}), CTX)
    assert res.issues[0].code is ErrorCode.E_UNSAFE_ARCHIVE
    res = import_bytes("x.zip", _zip({"C:/_chat.txt": ANDROID_RU.encode()}), CTX)
    assert res.issues[0].code is ErrorCode.E_UNSAFE_ARCHIVE
    many = _zip({f"m{i}.jpg": b"x" for i in range(5)} | {"_chat.txt": ANDROID_RU.encode()})
    res = import_bytes("x.zip", many, CTX, Limits(max_zip_entries=4))
    assert res.issues[0].code is ErrorCode.E_UNSAFE_ARCHIVE


def test_zip_bomb_chat_rejected_without_inflating() -> None:
    bomb = _zip({"_chat.txt": b"31.12.2025, 21:15 - A: " + b"0" * (8 * 1024 * 1024)})
    res = import_bytes("x.zip", bomb, CTX)
    assert res.records == () and res.issues[0].code is ErrorCode.E_UNSAFE_ARCHIVE
    big = _zip({"_chat.txt": ANDROID_RU.encode() * 50}, zipfile.ZIP_STORED)
    res = import_bytes("x.zip", big, CTX, Limits(max_zip_uncompressed=1000))
    assert res.issues[0].code is ErrorCode.E_UNSAFE_ARCHIVE


def test_zip_media_not_counted_against_text_budget() -> None:
    """Media-heavy exports are normal: only the chat member is size-checked and read."""
    blob = _zip({"_chat.txt": ANDROID_RU.encode(), "v.mp4": bytes(range(256)) * 400}, zipfile.ZIP_STORED)
    res = import_bytes("x.zip", blob, CTX, Limits(max_zip_uncompressed=60_000))
    assert len(res.records) == 3


def test_corrupt_zip() -> None:
    assert parse_whatsapp_zip(b"PK\x03\x04 broken", CTX, Limits()).issues[0].code is ErrorCode.E_PARSE_FAILED
    res = import_bytes("x.zip", b"not a zip at all", CTX)
    assert res.issues[0].code is ErrorCode.E_PARSE_FAILED


def test_unreadable_times_count_against_every_order() -> None:
    from uki.ingest.whatsapp import _backward_steps

    msgs = [_m(1, 2, 25, hh=25), _m(2, 1, 25), _m(1, 3, 25)]  # hour 25: no order makes the first one a time
    assert _backward_steps(msgs, "dmy") == 1  # unreadable; then 2 Jan -> 1 Mar runs forward
    assert _backward_steps(msgs, "mdy") == 2  # unreadable; then Feb 1 -> Jan 3 runs backward
    assert date_order(msgs, twelve_hour=True) == "dmy"


def test_whitespace_only_body_dropped() -> None:
    res, st = _parse("31.12.2025, 21:15 - Айгерим: \u200b \n31.12.2025, 21:16 - Айгерим: ok\n")
    assert [r.text for r in res.records] == ["ok"] and st.empty == 1


def test_record_over_max_text_is_an_issue() -> None:
    huge = "я" * 200_001
    res, _ = _parse(f"31.12.2025, 21:15 - Айгерим: {huge}\n31.12.2025, 21:16 - Айгерим: ok\n")
    assert [r.text for r in res.records] == ["ok"]
    assert [(i.code, i.index) for i in res.issues] == [(ErrorCode.E_PARSE_FAILED, 0)]


def test_zip_member_with_wrong_crc_is_a_parse_failure() -> None:
    blob = bytearray(_zip({"_chat.txt": ANDROID_RU.encode()}, zipfile.ZIP_STORED))
    pos = blob.index("Айгерим".encode())
    blob[pos] ^= 0xFF  # flip one byte of the stored data: the header's CRC no longer matches
    res = import_bytes("x.zip", bytes(blob), CTX)
    assert res.records == () and res.issues[0].code is ErrorCode.E_PARSE_FAILED


@pytest.mark.parametrize("hour", ["00", "13", "25"])
def test_invalid_twelve_hour_time_does_not_wrap(hour: str) -> None:
    res, _ = _parse(f"12/31/25, {hour}:00 PM - Айгерим: invalid\n12/31/25, 12:01 PM - Айгерим: ok")
    assert [r.ts for r in res.records] == ["2025-12-31T12:01:00"]
    assert [i.index for i in res.issues] == [0]


def test_invalid_day_does_not_switch_the_whole_export_to_year_first() -> None:
    res, _ = _parse("32.12.25, 12:00 - Айгерим: invalid\n31.12.25, 12:01 - Айгерим: ok")
    assert [r.text for r in res.records] == ["ok"]
    assert [i.index for i in res.issues] == [0]
