"""PDF text extraction (pypdf, BSD-3). Headers/footers and page numbers are removed heuristically."""

from __future__ import annotations

import io
import re
from collections import Counter

from pypdf import PdfReader

from uki.core.errors import ErrorCode
from uki.ingest.base import ImportContext, ImportIssue, ImportResult, make_record
from uki.ingest.limits import Limits
from uki.ingest.structured import Line, assemble
from uki.ingest.text import EPOCH
from uki.lang.normalize import normalize_text

_PAGE_NO = re.compile(r"^[-–\s]*\d{1,4}[-–\s]*$")
_EDGE = 2  # lines at top/bottom of a page considered for running headers/footers


def _page_lines(reader: PdfReader, limits: Limits) -> list[list[str]]:
    pages = []
    for page in reader.pages[: limits.max_pdf_pages]:
        text = normalize_text(page.extract_text() or "")
        pages.append([ln for ln in text.split("\n") if ln.strip()])
    return pages


def _running(pages: list[list[str]]) -> set[str]:
    if len(pages) < 2:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages:
        counts.update(set(lines[:_EDGE] + lines[-_EDGE:]))
    return {ln for ln, c in counts.items() if c >= max(2, len(pages) // 2 + 1)}


def parse_pdf(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    reader = PdfReader(io.BytesIO(data), strict=False)
    if reader.is_encrypted:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_UNSUPPORTED),))
    pages = _page_lines(reader, limits)
    running = _running(pages)
    lines: list[Line] = []
    for lines_of_page in pages:
        kept = [ln for ln in lines_of_page if ln not in running and not _PAGE_NO.match(ln)]
        lines.extend(Line(ln, "paragraph") for ln in kept)
        lines.append(Line("", None))
    text, blocks = assemble(lines)
    if not text:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_UNSUPPORTED),))  # likely a scan: OCR is W2+
    rec = make_record(
        source_type="pdf", ctx=ctx, loc={"pages": len(pages)}, text=text, ts=EPOCH, role="user", structure=blocks
    )
    return ImportResult(records=(rec,))
