"""DOCX (python-docx, MIT) with a zip-safety pre-check (zip bomb, path traversal)."""

from __future__ import annotations

import io
import re
import zipfile

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.base import ImportContext, ImportResult, make_record
from uki.ingest.limits import Limits
from uki.ingest.structured import Line, assemble
from uki.ingest.text import EPOCH
from uki.lang.normalize import normalize_text

_HEADING = re.compile(r"^(Heading|Заголовок|Title)\s*(\d*)", re.IGNORECASE)


def check_zip(data: bytes, limits: Limits) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = z.infolist()
        total = sum(i.file_size for i in infos)
        packed = max(1, sum(i.compress_size for i in infos))
        unsafe = any(
            i.filename.startswith(("/", "\\")) or ".." in i.filename.replace("\\", "/").split("/") for i in infos
        )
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


def _table_lines(t: Table) -> list[Line]:
    rows = [" | ".join(normalize_text(c.text) for c in row.cells) for row in t.rows]
    return [Line(r, "table") for r in rows if r.strip(" |")]


def parse_docx(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    check_zip(data, limits)
    document = docx.Document(io.BytesIO(data))
    lines: list[Line] = []
    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            lines.append(_paragraph_line(item))
        else:
            lines.extend(_table_lines(item))
    text, blocks = assemble([ln for ln in lines if ln.text])
    if not text:
        return ImportResult()
    rec = make_record(source_type="docx", ctx=ctx, loc={"doc": 0}, text=text, ts=EPOCH, role="user", structure=blocks)
    return ImportResult(records=(rec,))
