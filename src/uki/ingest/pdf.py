"""PDF text extraction (pypdf, BSD-3). Headers/footers and page numbers are removed heuristically."""

from __future__ import annotations

import io
import re
from collections import Counter

from pypdf import PasswordType, PdfReader
from pypdf.errors import PyPdfError
from pypdf.generic import ArrayObject, IndirectObject

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.base import ImportContext, ImportIssue, ImportResult, make_records
from uki.ingest.limits import Deadline, Limits
from uki.ingest.structured import Line, assemble
from uki.ingest.text import EPOCH
from uki.lang.normalize import normalize_text

_PAGE_NO = re.compile(r"^[-–\s]*\d{1,4}[-–\s]*$")
_EDGE = 2  # lines at top/bottom of a page considered for running headers/footers


def _ref_key(obj: object) -> object:
    if isinstance(obj, IndirectObject):
        return (obj.idnum, obj.generation)
    if isinstance(obj, ArrayObject):
        keys = tuple(_ref_key(o) for o in obj)
        return None if any(k is None for k in keys) else keys
    return None


def _page_key(page: object) -> object:
    """Pages sharing the same content stream + resources extract identically (decompression bomb guard)."""
    try:
        contents, resources = page.raw_get("/Contents"), page.raw_get("/Resources")  # type: ignore[attr-defined]
    except KeyError:
        return None
    ck, rk = _ref_key(contents), _ref_key(resources)
    return (ck, rk) if ck is not None and rk is not None else None


def _page_lines(reader: PdfReader, limits: Limits, budget: Deadline) -> list[list[str]]:
    pages: list[list[str]] = []
    cache: dict[object, tuple[list[str], int]] = {}
    chars = 0
    for page in reader.pages[: limits.max_pdf_pages]:
        budget.check()
        key = _page_key(page)
        if key is not None and key in cache:
            lines, n = cache[key]
        else:
            text = normalize_text(page.extract_text() or "")
            lines, n = [ln for ln in text.split("\n") if ln.strip()], len(text)
            if key is not None:
                cache[key] = (lines, n)
        chars += n  # cached pages count too: a shared stream must not multiply text past the budget
        if chars > limits.max_chars:
            raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"chars": chars})
        pages.append(lines)
    return pages


def _running(pages: list[list[str]]) -> set[str]:
    if len(pages) < 2:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update(set(lines[:_EDGE] + lines[-_EDGE:]))
    return {ln for ln, c in counts.items() if c >= max(2, len(pages) // 2 + 1)}


def _body_lines(pages: list[list[str]]) -> list[Line]:
    """Drop running headers/footers, and page numbers among the first/last `_EDGE` lines of each page only."""
    running = _running(pages)
    lines: list[Line] = []
    for page in pages:
        edge = set(range(min(_EDGE, len(page)))) | set(range(max(0, len(page) - _EDGE), len(page)))
        kept = [ln for k, ln in enumerate(page) if ln not in running and not (k in edge and _PAGE_NO.match(ln))]
        lines.extend(Line(ln, "paragraph") for ln in kept)
        lines.append(Line("", None))
    return lines


def _open(data: bytes) -> PdfReader | None:
    """Reader, or None when the file needs a password (owner-password-only files open with the empty one)."""
    reader = PdfReader(io.BytesIO(data), strict=False)
    if not reader.is_encrypted:
        return reader
    try:
        return reader if reader.decrypt("") != PasswordType.NOT_DECRYPTED else None
    except (PyPdfError, NotImplementedError):
        return None


def parse_pdf(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    budget = Deadline(limits.max_seconds)
    reader = _open(data)
    if reader is None:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_UNSUPPORTED),))
    truncated = len(reader.pages) > limits.max_pdf_pages
    pages = _page_lines(reader, limits, budget)
    text, blocks = assemble(_body_lines(pages))
    if not text:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_UNSUPPORTED),))  # likely a scan: OCR is W2+
    recs = make_records(
        source_type="pdf", ctx=ctx, loc={"pages": len(pages)}, text=text, ts=EPOCH, role="user", structure=blocks
    )
    issues = (ImportIssue(ErrorCode.E_BUDGET_EXCEEDED, limits.max_pdf_pages),) if truncated else ()
    return ImportResult(records=recs, issues=issues)
