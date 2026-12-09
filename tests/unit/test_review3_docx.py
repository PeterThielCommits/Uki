"""Review-3 regressions for DOCX: content controls, nested tables and tracked insertions are not lost."""

import io

import docx
import pytest
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.base import ImportContext
from uki.ingest.docx import parse_docx
from uki.ingest.limits import Limits

CTX = ImportContext(owner_id="u", source_uri="file:///doc.docx")
W = nsdecls("w")


def _save(d: docx.document.Document) -> bytes:
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def _sdt(inner: str) -> object:
    return parse_xml(f"<w:sdt {W}><w:sdtContent>{inner}</w:sdtContent></w:sdt>")


def _doc() -> docx.document.Document:
    d = docx.Document()
    d.add_paragraph("Visible paragraph.")
    body = d.element.body
    body.insert(len(body) - 1, _sdt("<w:p><w:r><w:t>Text inside content control.</w:t></w:r></w:p>"))
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text = "Outer cell"
    t.cell(0, 1).add_table(rows=1, cols=1).cell(0, 0).text = "Nested table text"
    p = d.add_paragraph("Before ")
    p._p.append(
        parse_xml(
            f'<w:ins {W} w:id="1" w:author="a" w:date="2026-01-01T00:00:00Z"><w:r><w:t>tracked insert</w:t></w:r></w:ins>'
        )
    )
    p._p.append(
        parse_xml(
            f'<w:del {W} w:id="2" w:author="a" w:date="2026-01-01T00:00:00Z"><w:r><w:delText>gone</w:delText></w:r></w:del>'
        )
    )
    return d


def test_sdt_nested_tables_and_insertions_are_read() -> None:
    (rec,) = parse_docx(_save(_doc()), CTX, Limits()).records
    lines = rec.text.split("\n")
    assert "Text inside content control." in lines
    assert any("Outer cell" in ln and "Nested table text" in ln for ln in lines)
    assert "Before tracked insert" in lines
    assert "gone" not in rec.text


def test_table_inside_sdt_is_read() -> None:
    d = docx.Document()
    body = d.element.body
    tbl = "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>cell in sdt</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
    body.insert(len(body) - 1, _sdt(tbl))
    (rec,) = parse_docx(_save(d), CTX, Limits()).records
    assert rec.text == "cell in sdt"


def test_nested_cells_count_against_max_cells() -> None:
    d = docx.Document()
    t = d.add_table(rows=1, cols=1)
    inner = t.cell(0, 0).add_table(rows=5, cols=5)
    inner.cell(0, 0).text = "x"
    with pytest.raises(UkiError) as err:
        parse_docx(_save(d), CTX, Limits(max_cells=10))
    assert err.value.code is ErrorCode.E_BUDGET_EXCEEDED


def test_sdt_text_counts_against_max_chars() -> None:
    d = docx.Document()
    body = d.element.body
    body.insert(len(body) - 1, _sdt(f"<w:p><w:r><w:t>{'x' * 500}</w:t></w:r></w:p>"))
    with pytest.raises(UkiError) as err:
        parse_docx(_save(d), CTX, Limits(max_chars=100))
    assert err.value.code is ErrorCode.E_BUDGET_EXCEEDED
