"""Review-3 regressions for the PDF importer: char budget on cached pages, page numbers, truncation, encryption."""

import io

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from uki.core.errors import ErrorCode
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.ingest.pdf import parse_pdf

CTX = ImportContext(owner_id="u", source_uri="file:///doc.pdf")


def _stream(lines: list[str]) -> DecodedStreamObject:
    ops = ["BT /F1 10 Tf 12 TL 50 800 Td"]
    ops += [f"({ln}) Tj T*" for ln in lines]
    ops.append("ET")
    s = DecodedStreamObject()
    s.set_data("\n".join(ops).encode("latin-1"))
    return s


def _pdf(pages: list[list[str]], shared_copies: int = 0, encrypt: tuple[str, str] | None = None) -> bytes:
    """One page per entry; with shared_copies > 0 the first page's content stream is reused that many times."""
    w = PdfWriter()
    font = DictionaryObject(
        {NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
         NameObject("/BaseFont"): NameObject("/Helvetica")}
    )  # fmt: skip
    fonts = DictionaryObject({NameObject("/F1"): w._add_object(font)})
    res = w._add_object(DictionaryObject({NameObject("/Font"): fonts}))
    shared = w._add_object(_stream(pages[0])) if shared_copies else None
    for lines in [pages[0]] * shared_copies if shared_copies else pages:
        p = w.add_blank_page(595, 842)
        p[NameObject("/Contents")] = shared if shared is not None else w._add_object(_stream(lines))
        p[NameObject("/Resources")] = res
    if encrypt is not None:
        w.encrypt(user_password=encrypt[0], owner_password=encrypt[1])
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_cached_pages_count_against_max_chars() -> None:
    page = [f"line {i} " + "x" * 90 for i in range(60)]  # ~6k chars, one stream shared by 400 pages
    res = import_bytes("a.pdf", _pdf([page], shared_copies=400), CTX, Limits(max_chars=50_000))
    assert res.records == ()
    assert [i.code for i in res.issues] == [ErrorCode.E_BUDGET_EXCEEDED]


def test_numeric_body_lines_are_kept_edge_page_numbers_dropped() -> None:
    page = ["Task 7. Compute 2^10.", "Answer:", "1024", "Year of the reform:", "1991", "- 250 -", "End.", "7"]
    (rec,) = parse_pdf(_pdf([page]), CTX, Limits()).records
    assert rec.text.split("\n") == page[:-1]  # only the trailing page number "7" is removed


def test_truncated_pdf_returns_record_and_reports_issue() -> None:
    pages = [[f"Chapter {i} body text about topic {i}."] for i in range(5)]
    res = parse_pdf(_pdf(pages), CTX, Limits(max_pdf_pages=3))
    assert len(res.records) == 1 and "Chapter 2" in res.records[0].text and "Chapter 3" not in res.records[0].text
    assert [(i.code, i.index) for i in res.issues] == [(ErrorCode.E_BUDGET_EXCEEDED, 3)]


def test_full_pdf_has_no_truncation_issue() -> None:
    res = parse_pdf(_pdf([["only page text"]]), CTX, Limits(max_pdf_pages=1))
    assert res.issues == () and len(res.records) == 1


def test_owner_password_only_pdf_is_read() -> None:
    res = parse_pdf(_pdf([["Bank statement balance 1200 KZT"]], encrypt=("", "owner-secret")), CTX, Limits())
    assert res.issues == ()
    assert res.records[0].text == "Bank statement balance 1200 KZT"


def test_user_password_pdf_is_still_unsupported() -> None:
    res = parse_pdf(_pdf([["secret"]], encrypt=("user-pw", "owner-pw")), CTX, Limits())
    assert res.records == ()
    assert [i.code for i in res.issues] == [ErrorCode.E_UNSUPPORTED]
