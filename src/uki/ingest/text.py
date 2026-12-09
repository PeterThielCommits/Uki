"""TXT / Markdown notes."""

from __future__ import annotations

import datetime as dt

from uki.core.types import SourceType
from uki.ingest.base import ImportContext, ImportResult, make_record
from uki.ingest.structured import assemble, markdown_lines
from uki.lang.normalize import normalize_text

EPOCH = dt.datetime(1970, 1, 1, tzinfo=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1251", errors="replace")


def parse_text(data: bytes, ctx: ImportContext, source_type: SourceType = "txt") -> ImportResult:
    text, blocks = assemble(markdown_lines(normalize_text(decode(data))))
    if not text:
        return ImportResult()
    rec = make_record(
        source_type=source_type, ctx=ctx, loc={"doc": 0}, text=text, ts=EPOCH, role="user", structure=blocks
    )
    return ImportResult(records=(rec,))
