"""PPTX (PowerPoint) slides: titles become headings, text boxes paragraphs, tables rows. Standard library only.

Decks are among the user's own documents (pitch decks, course slides, team proposals), so they feed RAG and the
knowledge stream like DOCX. The same zip safety as DOCX applies, and since OOXML never carries a DTD, a part that
declares one (the route to entity expansion) is refused rather than parsed. Slide numbers, dates and footers are
layout furniture, not the user's text, and are skipped.
"""

from __future__ import annotations

import io
import posixpath
import re
import zipfile
from collections.abc import Iterator
from xml.etree import ElementTree as ET  # noqa: N817

from uki.core.errors import ErrorCode, UkiError
from uki.ingest.archive import check_zip
from uki.ingest.base import ImportContext, ImportResult, make_records
from uki.ingest.limits import Deadline, Limits
from uki.ingest.structured import Line, assemble
from uki.ingest.text import EPOCH
from uki.lang.normalize import normalize_text

_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_SLIDE_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide"
_TITLES = frozenset({"title", "ctrTitle"})
_FURNITURE = frozenset({"sldNum", "dt", "ftr"})
_SLIDE_NAME = re.compile(r"ppt/slides/slide(\d{1,5})\.xml")


def _xml(z: zipfile.ZipFile, name: str) -> ET.Element:
    raw = z.read(name)
    text = _decoded(raw)
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise UkiError(ErrorCode.E_UNSAFE_ARCHIVE)
    try:
        return ET.fromstring(raw)  # noqa: S314 - no DTD (checked above), so no entity expansion or external fetch
    except ET.ParseError as err:
        raise UkiError(ErrorCode.E_PARSE_FAILED) from err


def _decoded(raw: bytes) -> str:
    """The part as text, in UTF-8 or UTF-16 (the two encodings OOXML allows; expat detects UTF-16 by its BOM or by
    "<" next to a NUL byte): a byte search for "<!DOCTYPE" misses a UTF-16 part, which the parser still reads."""
    utf16 = raw.startswith((b"\xff\xfe", b"\xfe\xff", b"<\x00", b"\x00<"))
    try:
        return raw.decode("utf-16" if utf16 and raw[:2] in (b"\xff\xfe", b"\xfe\xff")
                          else "utf-16-le" if raw[:2] == b"<\x00" else "utf-16-be" if utf16 else "utf-8-sig")
    except UnicodeDecodeError as err:
        if utf16:
            raise UkiError(ErrorCode.E_PARSE_FAILED) from err
        return raw.decode("latin-1")  # a legacy 8-bit encoding: its ASCII bytes still show a DTD; the parser decides


def slide_names(z: zipfile.ZipFile) -> list[str]:
    """Slides in presentation order (`p:sldIdLst` through the relationships); numeric file order as a fallback."""
    names = set(z.namelist())
    found = sorted((n for n in names if _SLIDE_NAME.fullmatch(n)), key=lambda n: int(_SLIDE_NAME.fullmatch(n).group(1)))  # type: ignore[union-attr]
    if "ppt/presentation.xml" not in names or "ppt/_rels/presentation.xml.rels" not in names:
        return found
    rels = {
        r.get("Id"): posixpath.normpath(posixpath.join("ppt", r.get("Target", "")))
        for r in _xml(z, "ppt/_rels/presentation.xml.rels").iter(f"{_REL}Relationship")
        if r.get("Type") == _SLIDE_REL
    }
    ordered = [rels.get(s.get(f"{_R}id")) for s in _xml(z, "ppt/presentation.xml").iter(f"{_P}sldId")]
    listed = [n for n in ordered if n in names and n is not None]
    return listed or found


def _placeholder(sp: ET.Element) -> str:
    ph = sp.find(f"{_P}nvSpPr/{_P}nvPr/{_P}ph")
    return "" if ph is None else ph.get("type", "body")


def _paragraphs(body: ET.Element) -> Iterator[str]:
    for p in body.iter(f"{_A}p"):
        yield normalize_text("".join(t.text or "" for t in p.iter(f"{_A}t")))


class _Budget:
    def __init__(self, limits: Limits) -> None:
        self.limits, self.deadline, self.chars, self.cells = limits, Deadline(limits.max_seconds), 0, 0

    def take(self, text: str, cells: int = 0) -> str:
        self.deadline.check()
        self.chars, self.cells = self.chars + len(text), self.cells + cells
        if self.chars > self.limits.max_chars:
            raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"chars": self.chars})
        if self.cells > self.limits.max_cells:
            raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"cells": self.cells})
        return text


def _shapes(tree: ET.Element, budget: _Budget) -> Iterator[Line]:
    """Shapes in z-order, descending into groups; tables as one line per row."""
    for el in tree:
        if el.tag == f"{_P}grpSp":
            yield from _shapes(el, budget)
        elif el.tag == f"{_P}sp":
            kind = _placeholder(el)
            body = el.find(f"{_P}txBody")
            if body is None or kind in _FURNITURE:
                continue
            for text in _paragraphs(body):
                if text:
                    yield Line(budget.take(text), "heading", 1) if kind in _TITLES else Line(budget.take(text), "paragraph")
        elif el.tag == f"{_P}graphicFrame":
            for tr in el.iter(f"{_A}tr"):
                cells = [" ".join(t for t in _paragraphs(tc) if t) for tc in tr.iter(f"{_A}tc")]
                row = " | ".join(cells)
                if row.strip(" |"):
                    yield Line(budget.take(row, len(cells)), "table")


def parse_pptx(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    check_zip(data, limits)
    budget = _Budget(limits)
    lines: list[Line] = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in slide_names(z):
            tree = _xml(z, name).find(f"{_P}cSld/{_P}spTree")
            slide = list(_shapes(tree, budget)) if tree is not None else []
            if slide:
                lines.extend([*([Line("", None)] if lines else []), *slide])
    text, blocks = assemble(lines)
    if not text:
        return ImportResult()
    recs = make_records(source_type="pptx", ctx=ctx, loc={"doc": 0}, text=text, ts=EPOCH, role="user", structure=blocks)
    return ImportResult(records=recs)
