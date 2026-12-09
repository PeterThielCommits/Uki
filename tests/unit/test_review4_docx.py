"""Review 4: DOCX rows and cells wrapped in content controls, and the text of tabs / line breaks / hyphens."""

import io

import docx
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from uki.ingest.base import ImportContext
from uki.ingest.docx import parse_docx
from uki.ingest.limits import Limits

W = nsdecls("w")


def _parse(d: docx.document.Document) -> list[str]:
    buf = io.BytesIO()
    d.save(buf)
    res = parse_docx(buf.getvalue(), ImportContext("u", "f"), Limits())
    return res.records[0].text.split("\n") if res.records else []


def _p(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def test_row_wrapped_in_a_content_control_is_read() -> None:
    d = docx.Document()
    t = d.add_table(rows=1, cols=1)
    t.cell(0, 0).text = "plain row"
    t._tbl.append(parse_xml(f"<w:sdt {W}><w:sdtContent><w:tr><w:tc>{_p('wrapped row')}</w:tc></w:tr></w:sdtContent></w:sdt>"))
    assert _parse(d) == ["plain row", "wrapped row"]


def test_cell_wrapped_in_a_content_control_is_read() -> None:
    d = docx.Document()
    t = d.add_table(rows=1, cols=1)
    t.cell(0, 0).text = "first"
    t._tbl.tr_lst[0].append(parse_xml(f"<w:sdt {W}><w:sdtContent><w:tc>{_p('second')}</w:tc></w:sdtContent></w:sdt>"))
    assert _parse(d) == ["first | second"]


def test_tabs_breaks_and_non_breaking_hyphens_keep_their_meaning() -> None:
    d = docx.Document()
    d.add_paragraph("")._p.append(parse_xml(
        f"<w:r {W}><w:t>до</w:t><w:tab/><w:t>после</w:t><w:br/><w:t>строка</w:t><w:noBreakHyphen/><w:t>два</w:t></w:r>"))  # fmt: skip
    out = _parse(d)
    assert "до" in out[0] and "после" in " ".join(out) and "строка-два" in " ".join(out)
    assert "дополсле" not in "".join(out) and "допосле" not in "".join(out)
    assert "до после" in " ".join(out).replace("\t", " ")  # the tab is a separator, not nothing


def test_deleted_text_is_still_not_read() -> None:
    d = docx.Document()
    p = d.add_paragraph("kept ")
    p._p.append(parse_xml(f"<w:del {W} w:id='1' w:author='a' w:date='2026-01-01T00:00:00Z'><w:r><w:delText>gone</w:delText></w:r></w:del>"))
    assert _parse(d) == ["kept"]
