"""Review-3 regressions: TXT decoding, char budget, and documents longer than one record (MAX_TEXT)."""

import codecs

import pytest

from uki.core.errors import ErrorCode
from uki.core.types import MAX_TEXT, Block
from uki.dataset.knowledge import extract_knowledge
from uki.dataset.split import split_by_conversation
from uki.ingest.base import ImportContext, make_records
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.ingest.text import decode

CTX = ImportContext(owner_id="u", source_uri="file:///notes.md")
NOTE = "Привет, это моя заметка про экзамен.\nФотосинтез — процесс образования органики.\n"


def test_one_stray_byte_does_not_garble_utf8() -> None:
    text = decode(NOTE.encode() + "ё".encode()[:1])
    assert text.startswith("Привет, это моя заметка")
    assert text.endswith("�")


@pytest.mark.parametrize("codec", ["utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"])
def test_utf16_and_utf32_with_bom(codec: str) -> None:
    bom = {"utf-16-le": codecs.BOM_UTF16_LE, "utf-16-be": codecs.BOM_UTF16_BE,
           "utf-32-le": codecs.BOM_UTF32_LE, "utf-32-be": codecs.BOM_UTF32_BE}.get(codec, b"")  # fmt: skip
    assert decode(bom + "Привет мир".encode(codec)) == "Привет мир"


def test_cp1251_still_detected() -> None:
    assert decode("Привет, мир. Это старый файл в кодировке Windows.".encode("cp1251")).startswith("Привет, мир")


def test_utf8_bom_is_stripped() -> None:
    assert decode(codecs.BOM_UTF8 + "Сәлем".encode()) == "Сәлем"


def test_txt_honours_max_chars() -> None:
    res = import_bytes("big.txt", ("абв " * 600).encode(), CTX, Limits(max_chars=1000))
    assert res.records == ()
    assert [i.code for i in res.issues] == [ErrorCode.E_BUDGET_EXCEEDED]


def test_long_note_becomes_several_records() -> None:
    para = "Конспект лекции: фотосинтез, хлоропласты, световая и темновая фазы."
    text = "# Биология\n" + "\n".join(f"{para} {i}" for i in range(3200))
    res = import_bytes("lectures.md", text.encode(), CTX)
    assert res.issues == ()
    assert len(res.records) == 2
    assert all(len(r.text) <= MAX_TEXT for r in res.records)
    assert "\n".join(r.text for r in res.records) == text.replace("# Биология", "Биология")
    assert [r.source.loc["part"] for r in res.records] == [0, 1]
    assert len({r.id for r in res.records}) == 2
    for rec in res.records:
        assert rec.structure and all(
            rec.text[b.start : b.end].startswith(("Биология", "Конспект")) for b in rec.structure
        )
    assert res.records[0].text[: res.records[0].structure[0].end] == "Биология"


def test_single_overlong_line_is_hard_split() -> None:
    res = import_bytes("blob.txt", ("я" * (MAX_TEXT + 10)).encode(), CTX)
    assert [len(r.text) for r in res.records] == [MAX_TEXT, 10]


def test_short_note_keeps_its_record_id_and_loc() -> None:
    (rec,) = import_bytes("short.md", b"hello", CTX).records
    assert dict(rec.source.loc) == {"doc": 0}


def test_blocks_are_rebased_and_clipped_per_part() -> None:
    text = "aaaa\nbbbb\ncccc"
    blocks = (Block("paragraph", 0, 4), Block("table", 5, 14), Block("paragraph", 10, 14))
    recs = make_records(source_type="txt", ctx=CTX, loc={"doc": 0}, text=text, ts="2026-01-01T00:00:00Z",
                        role="user", structure=blocks, max_len=9)  # fmt: skip
    assert [r.text for r in recs] == ["aaaa\nbbbb", "cccc"]
    assert [(b.start, b.end) for b in recs[0].structure] == [(0, 4), (5, 9)]
    assert [(b.kind, b.start, b.end) for b in recs[1].structure] == [("table", 0, 4), ("paragraph", 0, 4)]


def test_parts_of_one_document_share_the_split_group() -> None:
    defs = "\n".join(f"- **Термин{i}** — это определение номер {i} для экзамена по биологии." for i in range(4000))
    recs = import_bytes("bio.md", defs.encode(), CTX).records
    assert len(recs) >= 2
    examples = extract_knowledge(recs)
    assert len({e.conversation for e in examples}) == 1
    for seed in range(5):
        train, hold = split_by_conversation(examples, seed, 0.1, 5)
        assert not train or not hold  # one document: never on both sides


def test_mostly_ascii_cp1251_is_not_mistaken_for_damaged_utf8() -> None:
    from uki.ingest.text import decode

    data = ("config line " * 400 + "Привет, мир").encode("cp1251")  # < 1% non-ASCII bytes, all cp1251
    assert decode(data).endswith("Привет, мир")


def test_damaged_utf8_with_few_cyrillic_letters_stays_utf8() -> None:
    from uki.ingest.text import decode

    data = ("x" * 50 + "Привет").encode() + b"\xff" + "мир".encode()
    assert decode(data) == "x" * 50 + "Привет�мир"
