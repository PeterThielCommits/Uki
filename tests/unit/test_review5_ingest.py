"""Review 5: PPTX DTD check in every encoding, DOCX inline wrappers, quoted WhatsApp senders, emoji ZWJ."""

import pytest

_A = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')  # fmt: skip


def _deck(slide: bytes) -> bytes:
    import io
    import zipfile

    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("ppt/slides/slide1.xml", slide)
    return b.getvalue()


def _slide(text: str, decl: str = "", dtd: str = "") -> str:
    return (f'<?xml version="1.0"{decl}?>{dtd}<p:sld {_A}><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}'
            "</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>")  # fmt: skip


@pytest.mark.parametrize("enc", ["utf-16", "utf-16-le", "utf-16-be"])
def test_pptx_dtd_in_a_utf16_part_is_refused(enc: str) -> None:
    from uki.core.errors import ErrorCode
    from uki.ingest.base import ImportContext
    from uki.ingest.dispatch import import_bytes

    evil = _slide("&a;", ' encoding="UTF-16"', '<!DOCTYPE x [<!ENTITY a "AAAA">]>').encode(enc)
    res = import_bytes("a.pptx", _deck(evil), ImportContext("me", "p1"))
    assert not res.records and any(i.code is ErrorCode.E_UNSAFE_ARCHIVE for i in res.issues)


def test_pptx_utf16_part_without_dtd_is_read() -> None:
    from uki.ingest.base import ImportContext
    from uki.ingest.dispatch import import_bytes

    ok = _slide("Привет мир это слайд", ' encoding="UTF-16"').encode("utf-16")
    assert [r.text for r in import_bytes("a.pptx", _deck(ok), ImportContext("me", "p1")).records] == [
        "Привет мир это слайд"
    ]


def test_docx_text_inside_inline_wrappers_is_kept_and_deletions_dropped() -> None:
    import io

    docx = pytest.importorskip("docx")
    from docx.oxml import parse_xml

    from uki.ingest.base import ImportContext
    from uki.ingest.dispatch import import_bytes

    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    d = docx.Document()
    p = d.add_paragraph("before ")
    for frag in (f"<w:sdt {w}><w:sdtContent><w:r><w:t>SDT </w:t></w:r></w:sdtContent></w:sdt>",
                 f"<w:smartTag {w}><w:r><w:t>SMART </w:t></w:r></w:smartTag>",
                 f"<w:fldSimple {w}><w:r><w:t>FLD </w:t></w:r></w:fldSimple>",
                 f"<w:del {w}><w:r><w:delText>GONE </w:delText></w:r></w:del>",
                 f"<w:r {w}><w:t>after</w:t></w:r>"):  # fmt: skip
        p._p.append(parse_xml(frag))
    b = io.BytesIO()
    d.save(b)
    texts = [r.text for r in import_bytes("a.docx", b.getvalue(), ImportContext("me", "p1")).records]
    assert texts == ["before SDT SMART FLD after"]


def test_whatsapp_sender_with_quotes_in_the_name_is_a_participant() -> None:
    from uki.ingest.base import ImportContext
    from uki.ingest.dispatch import import_bytes

    chat = ('31.12.2025, 21:15 - Айгерим "Ай": привет\n31.12.2025, 21:16 - Bob: hi\n'
            '31.12.2025, 21:17 - Bob changed the subject to "План: лето"\n'
            "31.12.2025, 21:18 - Dana «Д»: ок\n31.12.2025, 21:19 - Dana «Д»: да\n")  # fmt: skip
    res = import_bytes("chat.txt", chat.encode(), ImportContext("x", "p1", owner_names=('Айгерим "Ай"',)))
    assert [(r.author.role, r.text) for r in res.records] == [("user", "привет"), ("other", "hi"), ("other", "ок"),
                                                               ("other", "да")]  # fmt: skip
    assert not res.issues


def test_normalize_keeps_emoji_zwj_sequences_only() -> None:
    from uki.lang.normalize import normalize_text

    assert normalize_text("👨‍👩‍👧") == "👨‍👩‍👧"
    assert normalize_text("при‍вет​") == "привет"


def test_pptx_legacy_8bit_part_is_still_parsed_and_its_dtd_still_refused() -> None:
    from uki.core.errors import ErrorCode
    from uki.ingest.base import ImportContext
    from uki.ingest.dispatch import import_bytes

    ok = _slide("Привет мир это слайд", ' encoding="windows-1251"').encode("cp1251")
    assert [r.text for r in import_bytes("a.pptx", _deck(ok), ImportContext("me", "p1")).records] == [
        "Привет мир это слайд"
    ]
    evil = _slide("&a;", ' encoding="windows-1251"', '<!DOCTYPE x [<!ENTITY a "Ж">]>').encode("cp1251")
    res = import_bytes("a.pptx", _deck(evil), ImportContext("me", "p1"))
    assert any(i.code is ErrorCode.E_UNSAFE_ARCHIVE for i in res.issues)
