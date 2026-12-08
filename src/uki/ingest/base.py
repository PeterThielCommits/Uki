"""Shared ingest types and helpers: stable ids, record construction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from uki.core.errors import ErrorCode
from uki.core.types import Author, Block, Lang, Record, Role, Source, SourceType
from uki.lang.langid import detect


@dataclass(frozen=True)
class ImportContext:
    owner_id: str | None
    source_uri: str


@dataclass(frozen=True)
class ImportIssue:
    code: ErrorCode
    index: int = -1  # message/page index, never content


@dataclass(frozen=True)
class ImportResult:
    records: tuple[Record, ...] = ()
    issues: tuple[ImportIssue, ...] = ()


def short_hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def record_id(source_type: str, uri_hash: str, loc: str, text: str) -> str:
    return "rec_" + short_hash(source_type, uri_hash, loc, text)


def make_record(
    *,
    source_type: SourceType,
    ctx: ImportContext,
    loc: dict[str, Any],
    text: str,
    ts: str,
    role: Role,
    author_id: str | None = None,
    structure: tuple[Block, ...] = (),
    meta: dict[str, Any] | None = None,
) -> Record:
    uri_hash = short_hash("uri", ctx.source_uri)
    lang = detect(text)
    return Record(
        id=record_id(source_type, uri_hash, repr(sorted(loc.items())), text),
        source=Source(type=source_type, uri_hash=uri_hash, loc=loc),
        author=Author(role=role, id_hash=short_hash("author", author_id) if author_id else None),
        ts=ts,
        lang=Lang(primary=lang.primary, script=lang.script, mixed_ratio=lang.mixed_ratio),
        text=text,
        structure=structure,
        meta=meta or {},
    )
