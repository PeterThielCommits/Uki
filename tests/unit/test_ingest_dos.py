"""Regression tests for the security review (H2, H3, M3)."""

import io
import time
import zipfile

import docx
import pytest

from uki.core.errors import ErrorCode
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits

CTX = ImportContext("u", "dos")


def _gridspan_docx(span: int) -> bytes:
    d = docx.Document()
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text = "a"
    buf = io.BytesIO()
    d.save(buf)
    src = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "word/document.xml":
                data = data.replace(b"<w:tcPr>", f'<w:tcPr><w:gridSpan w:val="{span}"/>'.encode(), 1)
                if b"gridSpan" not in data:
                    data = data.replace(b"<w:tc>", f'<w:tc><w:tcPr><w:gridSpan w:val="{span}"/></w:tcPr>'.encode(), 1)
            z.writestr(item, data)
    return out.getvalue()


def test_h2_gridspan_bomb_is_bounded() -> None:
    blob = _gridspan_docx(5_000_000)
    t = time.perf_counter()
    res = import_bytes("x.docx", blob, CTX, Limits(max_seconds=5.0))
    assert time.perf_counter() - t < 8.0
    assert res.records or res.issues


def _shared_stream_pdf(pages: int, kb: int) -> bytes:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject

    w = PdfWriter()
    first = w.add_blank_page(612, 792)
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 72 700 Td (A) Tj ET\n" * (kb * 1024 // 34))
    ref = w._add_object(stream)
    first[NameObject("/Contents")] = ref
    for _ in range(pages - 1):
        p = w.add_blank_page(612, 792)
        p[NameObject("/Contents")] = ref
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_h3_shared_content_stream_pdf_is_bounded() -> None:
    blob = _shared_stream_pdf(60, 512)
    t = time.perf_counter()
    res = import_bytes("x.pdf", blob, CTX, Limits(max_seconds=5.0))
    assert time.perf_counter() - t < 10.0
    assert res.records or res.issues


def test_h3_budget_exceeded_reports_issue() -> None:
    blob = _shared_stream_pdf(60, 512)
    res = import_bytes("x.pdf", blob, CTX, Limits(max_seconds=0.001))
    assert res.issues and res.issues[0].code is ErrorCode.E_BUDGET_EXCEEDED


def test_m3_json_has_its_own_smaller_cap() -> None:
    res = import_bytes("big.json", b"[" + b"0," * 3_000_000 + b"0]", CTX, Limits(max_json_bytes=1_000_000))
    assert res.issues[0].code is ErrorCode.E_FILE_TOO_LARGE


@pytest.mark.parametrize("depth", [100, 5000])
def test_m3_deep_json_is_an_issue_not_a_crash(depth: int) -> None:
    res = import_bytes("deep.json", b"[" * depth + b"]" * depth, CTX)
    assert res.records == ()
