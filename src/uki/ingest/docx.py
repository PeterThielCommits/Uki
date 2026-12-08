"""DOCX (python-docx, MIT) with zip safety, cell/char caps and a wall-clock budget."""

from __future__ import annotations

import io
import re
import zipfile

import docx
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.base import ImportContext, ImportResult, make_record
from uki.ingest.limits import Deadline, Limits
from uki.ingest.structured import Line, assemble
from uki.ingest.text import EPOCH
from uki.lang.normalize import normalize_text

_HEADING = re.compile(r"^(Heading|Заголовок|Title)\s*(\d*)", re.IGNORECASE)


def check_zip(data: bytes, limits: Limits) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = z.infolist()
        total = sum(i.file_size for i in infos)
        packed = max(1, sum(i.compress_size for i in infos))
        names = (i.filename.replace("\\", "/") for i in infos)
        unsafe = any(n.startswith("/") or ".." in n.split("/") for n in names)
        if len(infos) > limits.max_zip_entries or total > limits.max_zip_uncompressed:
            raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"entries": len(infos)})
        if total / packed > limits.max_zip_ratio or unsafe:
            raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE, {"ratio": round(total / packed, 1)})


def _paragraph_line(p: Paragraph) -> Line:
    text = normalize_text(p.text)
    style = (p.style.name if p.style is not None else "") or ""
    heading = _HEADING.match(style)
    if heading:
        return Line(text, "heading", int(heading.group(2) or 1))
    if "list" in style.lower():
        return Line(text, "list_item")
    return Line(text, "paragraph" if text else None)


def _table_lines(t: Table, limits: Limits, budget: Deadline, cells_seen: list[int]) -> list[Line]:
    """Reads <w:tc> elements directly: python-docx `row.cells` expands gridSpan into N references."""
    out: list[Line] = []
    for tr in t._tbl.tr_lst:  # noqa: SLF001
        budget.check()
        texts = []
        for tc in tr.tc_lst:
            cells_seen[0] += 1
            if cells_seen[0] > limits.max_cells:
                raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"cells": cells_seen[0]})
            texts.append(normalize_text(_Cell(tc, t).text))
        row = " | ".join(texts)
        if row.strip(" |"):
            out.append(Line(row, "table"))
    return out


def parse_docx(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    budget = Deadline(limits.max_seconds)
    check_zip(data, limits)
    document = docx.Document(io.BytesIO(data))
    lines: list[Line] = []
    cells_seen = [0]
    chars = 0
    for item in document.iter_inner_content():
        budget.check()
        new = [_paragraph_line(item)] if isinstance(item, Paragraph) else _table_lines(item, limits, budget, cells_seen)
        chars += sum(len(ln.text) for ln in new)
        if chars > limits.max_chars:
            raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"chars": chars})
        lines.extend(new)
    text, blocks = assemble([ln for ln in lines if ln.text])
    if not text:
        return ImportResult()
    rec = make_record(source_type="docx", ctx=ctx, loc={"doc": 0}, text=text, ts=EPOCH, role="user", structure=blocks)
    return ImportResult(records=(rec,))
