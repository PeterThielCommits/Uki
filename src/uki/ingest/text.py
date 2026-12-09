"""TXT / Markdown notes."""

from __future__ import annotations

import codecs
import datetime as dt

from uki.core.errors import ErrorCode, UkiError
from uki.core.types import SourceType
from uki.ingest.base import ImportContext, ImportResult, make_records
from uki.ingest.limits import Limits
from uki.ingest.structured import assemble, markdown_lines
from uki.lang.normalize import normalize_text

EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
_BOMS = (  # UTF-32 first: its LE BOM starts with the UTF-16 LE BOM
    (codecs.BOM_UTF32_LE, "utf-32-le"), (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be"),
)  # fmt: skip
_UTF8_EVIDENCE = 4  # valid non-ASCII UTF-8 chars needed per bad sequence to call a file damaged UTF-8


def decode(data: bytes) -> str:
    """BOM-declared Unicode; else strict UTF-8; else UTF-8 with replacement when the valid multi-byte UTF-8
    characters clearly outnumber the bad sequences (a damaged UTF-8 file must not be garbled whole); else legacy
    cp1251. cp1251 Cyrillic almost never forms valid UTF-8, so a mostly-ASCII cp1251 file has no such evidence."""
    for bom, codec in _BOMS:
        if data.startswith(bom):
            return data[len(bom) :].decode(codec, errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    lenient = data.decode("utf-8", errors="replace")
    bad = lenient.count("\ufffd") - data.count("\ufffd".encode())
    valid = sum(1 for c in lenient if ord(c) > 0x7F and c != "\ufffd")
    if valid >= _UTF8_EVIDENCE * bad:
        return lenient
    return data.decode("cp1251", errors="replace")


def parse_text(
    data: bytes, ctx: ImportContext, source_type: SourceType = "txt", limits: Limits | None = None
) -> ImportResult:
    raw = decode(data)
    max_chars = (limits or Limits()).max_chars
    if len(raw) > max_chars:
        raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"chars": len(raw)})
    text, blocks = assemble(markdown_lines(normalize_text(raw)))
    if not text:
        return ImportResult()
    recs = make_records(
        source_type=source_type, ctx=ctx, loc={"doc": 0}, text=text, ts=EPOCH, role="user", structure=blocks
    )
    return ImportResult(records=recs)
