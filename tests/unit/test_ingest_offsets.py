"""Block offsets must index the final text: leading blank lines (a PDF whose first page is only a page number)
shifted every block by the stripped newlines and made the whole import fail schema validation."""

from __future__ import annotations

import io

import pytest

from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.structured import Line, assemble

CTX = ImportContext("owner", "offsets.pdf")


@pytest.mark.parametrize("lead", [1, 2, 5])
def test_assemble_blocks_index_the_returned_text(lead: int) -> None:
    lines = [Line("", None)] * lead + [Line("Title", "heading", 1), Line("", None), Line("body text", "paragraph")]
    text, blocks = assemble(lines)
    assert [text[b.start : b.end] for b in blocks] == ["Title", "body text"]


def test_assemble_trailing_blanks_do_not_move_blocks() -> None:
    text, blocks = assemble([Line("Title", "heading", 1), Line("", None), Line("", None)])
    assert text == "Title" and [text[b.start : b.end] for b in blocks] == ["Title"]


def _pdf(pages: list[list[str]]) -> bytes:
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for lines in pages:
        y = 800
        for ln in lines:
            c.drawString(72, y, ln)
            y -= 20
        c.showPage()
    c.save()
    return buf.getvalue()


def test_pdf_with_a_number_only_first_page_still_imports_with_correct_blocks() -> None:
    data = _pdf([["1"], ["Introduction", "The quick brown fox jumps over the lazy dog."], ["2"]])
    res = import_bytes("a.pdf", data, CTX)
    assert not res.issues
    (rec,) = res.records
    assert rec.text.startswith("Introduction")
    assert rec.structure and all(rec.text[b.start : b.end].strip() for b in rec.structure)
    assert rec.text[rec.structure[0].start : rec.structure[0].end] == "Introduction"
