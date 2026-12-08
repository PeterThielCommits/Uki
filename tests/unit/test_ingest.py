import json

import pytest

from uki.core.errors import ErrorCode
from uki.core.schema import is_valid
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.lang.normalize import normalize_text
from uki.synth.personas import make_personas
from uki.synth.world import build_world

CTX = ImportContext(owner_id="user1", source_uri="file:///export/result.json")


def _ok(res):
    assert all(is_valid("record.v1", r.to_dict()) for r in res.records)
    return res


def test_telegram_basic(tg_bytes: bytes) -> None:
    res = _ok(import_bytes("result.json", tg_bytes, CTX))
    texts = [r.text for r in res.records]
    assert texts[0] == "Сәлем! Қалайсың? ә ғ қ ң ө ұ ү һ і"  # 0 lost Kazakh letters
    assert texts[1] == "мой номер +7 701 123 45 67 👍"  # entity array flattened
    assert [r.author.role for r in res.records] == ["user", "other", "user"]
    assert res.records[2].meta["is_forwarded"] is True
    assert res.records[1].meta["reply_to"] == res.records[0].id
    assert len(res.records) == 3  # service, sticker, empty dropped
    assert res.records[0].lang.primary == "kk"
    assert res.records[0].ts == "2026-01-05T10:00:00Z"


def test_telegram_requires_explicit_owner(tg_bytes: bytes) -> None:
    res = import_bytes("result.json", tg_bytes, ImportContext(owner_id=None, source_uri="x"))
    assert res.records == ()
    assert res.issues[0].code is ErrorCode.E_OWNER_UNKNOWN


def test_telegram_full_export_with_chat_list(tg_export: dict) -> None:
    full = {"chats": {"list": [tg_export, {**tg_export, "id": 2}]}}
    res = _ok(import_bytes("result.json", json.dumps(full).encode(), CTX))
    assert len(res.records) == 6
    assert len({r.id for r in res.records}) == 6


def test_import_is_idempotent(tg_bytes: bytes) -> None:
    a = import_bytes("result.json", tg_bytes, CTX)
    b = import_bytes("result.json", tg_bytes, CTX)
    assert [r.id for r in a.records] == [r.id for r in b.records]


def test_synthetic_world_golden_no_lost_chars() -> None:
    p = make_personas(n=3, seed=5)[2]
    w = build_world(p, seed=5, n_messages=300)
    blob = json.dumps(w.telegram, ensure_ascii=False).encode()
    res = _ok(import_bytes("result.json", blob, ImportContext(p.owner_tg_id, "u")))
    plain = {m["id"]: m["text_plain"] for m in w.telegram["messages"] if m.get("text_plain")}
    assert len(res.records) == len(plain)
    for rec in res.records:
        assert rec.text == normalize_text(plain[rec.source.loc["message"]])


def test_text_and_markdown_structure(tmp_text) -> None:
    res = _ok(import_bytes("note.md", tmp_text.read_bytes(), CTX))
    (rec,) = res.records
    kinds = [b.kind for b in rec.structure]
    assert kinds.count("heading") == 2 and kinds.count("list_item") == 2
    head = rec.structure[0]
    assert rec.text[head.start : head.end] == "Тақырып"
    assert rec.author.role == "user"


def test_text_cp1251_fallback() -> None:
    res = import_bytes("old.txt", "Привет, мир".encode("cp1251"), CTX)
    assert res.records[0].text == "Привет, мир"


def test_docx(docx_bytes: bytes) -> None:
    res = _ok(import_bytes("doc.docx", docx_bytes, CTX))
    (rec,) = res.records
    assert "Фотосинтез — процесс" in rec.text
    assert "Термин | Мағынасы" in rec.text
    assert {b.kind for b in rec.structure} >= {"heading", "paragraph", "list_item", "table"}


def test_pdf_strips_headers_and_page_numbers(pdf_bytes: bytes) -> None:
    res = _ok(import_bytes("notes.pdf", pdf_bytes, CTX))
    (rec,) = res.records
    assert rec.text.count("Фотосинтез") == 3
    assert "Конспект по биологии" not in rec.text
    assert "\n2\n" not in f"\n{rec.text}\n"


@pytest.mark.parametrize("name", ["x.pdf", "x.docx", "x.json", "x.txt"])
def test_corrupt_files_become_issues(name: str) -> None:
    res = import_bytes(name, b"\x00\xff garbage \x13" * 10, CTX)
    assert res.records == () or name == "x.txt"
    if name != "x.txt":
        assert res.issues and res.issues[0].code is ErrorCode.E_PARSE_FAILED


def test_size_limit() -> None:
    res = import_bytes("big.txt", b"a" * 2000, CTX, limits=Limits(max_file_bytes=1000))
    assert res.issues[0].code is ErrorCode.E_FILE_TOO_LARGE


def test_zip_bomb_and_traversal_rejected(zip_bomb_docx: bytes, traversal_docx: bytes) -> None:
    for blob in (zip_bomb_docx, traversal_docx):
        res = import_bytes("evil.docx", blob, CTX)
        assert res.records == ()
        assert res.issues[0].code is ErrorCode.E_UNSAFE_ARCHIVE


def test_voice_unsupported_for_now() -> None:
    res = import_bytes("memo.ogg", b"OggS....", CTX)
    assert res.issues[0].code is ErrorCode.E_UNSUPPORTED
