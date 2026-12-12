"""DOCX (python-docx, MIT) with zip safety, cell/char caps and a wall-clock budget."""

from __future__ import annotations

import io
import re
from collections.abc import Iterator

import docx
from docx.blkcntnr import BlockItemContainer
from docx.oxml.ns import qn
from docx.oxml.xmlchemy import BaseOxmlElement
from docx.text.paragraph import Paragraph

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.archive import check_zip
from uki.ingest.base import ImportContext, ImportResult, make_records
from uki.ingest.limits import Deadline, Limits
from uki.ingest.structured import Line, assemble
from uki.ingest.text import EPOCH
from uki.lang.normalize import normalize_text

_HEADING = re.compile(r"^(Heading|Заголовок|Title)\s*(\d*)", re.IGNORECASE)
_P, _TBL, _TR, _TC, _SDT, _SDT_CONTENT = (qn(t) for t in ("w:p", "w:tbl", "w:tr", "w:tc", "w:sdt", "w:sdtContent"))
# runs of the paragraph itself, also inside the inline wrappers Word puts around them: tracked insertions, content
# controls (date pickers, form fields), smart tags, simple fields and custom XML; never deletions (`w:del`)
_WRAP = ("w:ins", "w:sdt/w:sdtContent", "w:smartTag", "w:fldSimple", "w:customXml")
_RUNS = " | ".join(["w:r", "w:hyperlink", *(f"{w}/w:r | {w}/w:hyperlink" for w in _WRAP)])


class _Walk:
    """Running caps for one document: cells, chars (counted once, at the paragraph that holds them), deadline."""

    def __init__(self, limits: Limits) -> None:
        self.limits, self.deadline, self.cells, self.chars = limits, Deadline(limits.max_seconds), 0, 0

    def cell(self) -> None:
        self.cells += 1
        if self.cells > self.limits.max_cells:
            raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"cells": self.cells})

    def text(self, p: BaseOxmlElement) -> str:
        """Paragraph text incl. hyperlinks and tracked insertions (`w:ins`); deletions (`w:del`) are skipped."""
        self.deadline.check()
        out = "".join(e.text for e in p.xpath(_RUNS))
        self.chars += len(out)
        if self.chars > self.limits.max_chars:
            raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"chars": self.chars})
        return out


def _children(parent: BaseOxmlElement, *tags: str) -> Iterator[BaseOxmlElement]:
    """Children with one of `tags` in document order, descending into content controls (`w:sdt`), which Word puts
    around paragraphs, tables, rows and cells alike."""
    for child in parent.iterchildren():
        if child.tag in tags:
            yield child
        elif child.tag == _SDT:
            for content in child.iterchildren(_SDT_CONTENT):
                yield from _children(content, *tags)


def _blocks(parent: BaseOxmlElement) -> Iterator[BaseOxmlElement]:
    """`w:p` / `w:tbl` children in document order."""
    return _children(parent, _P, _TBL)


def _paragraph_line(p: BaseOxmlElement, body: BlockItemContainer, walk: _Walk) -> Line:
    text = normalize_text(walk.text(p))
    para = Paragraph(p, body)
    style = (para.style.name if para.style is not None else "") or ""
    heading = _HEADING.match(style)
    if heading:
        return Line(text, "heading", int(heading.group(2) or 1))
    if "list" in style.lower():
        return Line(text, "list_item")
    return Line(text, "paragraph" if text else None)


def _cell_text(tc: BaseOxmlElement, walk: _Walk) -> str:
    walk.cell()
    parts = [walk.text(el) if el.tag == _P else " / ".join(_row_texts(el, walk)) for el in _blocks(tc)]
    return normalize_text("\n".join(parts))


def _row_texts(tbl: BaseOxmlElement, walk: _Walk) -> list[str]:
    """Reads <w:tc> elements directly: python-docx `row.cells` expands gridSpan into N references."""
    rows = []
    for tr in _children(tbl, _TR):
        walk.deadline.check()
        row = " | ".join(_cell_text(tc, walk) for tc in _children(tr, _TC))
        if row.strip(" |"):
            rows.append(row)
    return rows


def parse_docx(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    walk = _Walk(limits)
    check_zip(data, limits)
    document = docx.Document(io.BytesIO(data))
    body = document._body  # noqa: SLF001 - parent for style lookups of paragraphs anywhere in the body
    lines: list[Line] = []
    for el in _blocks(document.element.body):
        walk.deadline.check()
        lines.extend(
            [_paragraph_line(el, body, walk)] if el.tag == _P else [Line(r, "table") for r in _row_texts(el, walk)]
        )
    text, blocks = assemble([ln for ln in lines if ln.text])
    if not text:
        return ImportResult()
    recs = make_records(source_type="docx", ctx=ctx, loc={"doc": 0}, text=text, ts=EPOCH, role="user", structure=blocks)
    return ImportResult(records=recs)
