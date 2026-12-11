"""Shared ingest types and helpers: stable ids, record construction."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from uki.core.errors import ErrorCode
from uki.core.types import MAX_TEXT, Author, Block, Lang, Record, Role, Source, SourceType
from uki.lang.langid import detect


@dataclass(frozen=True)
class ImportContext:
    owner_id: str | None
    source_uri: str
    # other names the owner appears under in chat exports that carry no ids (WhatsApp: display name, phone number)
    owner_names: tuple[str, ...] = ()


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


def part_spans(text: str, max_len: int = MAX_TEXT) -> list[tuple[int, int]]:
    """Cut `text` into spans of at most `max_len` chars at line boundaries; only a single line longer than
    `max_len` is hard-split. Parts never start or end on a blank line."""
    spans: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    pos = 0
    for line in text.split("\n"):
        ls, le = pos, pos + len(line)
        pos = le + 1
        if ls == le:
            continue
        if le - ls > max_len:
            spans.extend([cur] if cur else [])
            spans.extend((k, min(le, k + max_len)) for k in range(ls, le, max_len))
            cur = None
        elif cur is None or le - cur[0] > max_len:
            spans.extend([cur] if cur else [])
            cur = (ls, le)
        else:
            cur = (cur[0], le)
    return spans + ([cur] if cur else [])


def _rebase(blocks: tuple[Block, ...], start: int, end: int) -> tuple[Block, ...]:
    """Blocks clipped to [start, end) with offsets relative to `start`."""
    out = []
    for b in blocks:
        s, e = max(b.start, start), min(b.end, end)
        if s < e:
            out.append(Block(kind=b.kind, start=s - start, end=e - start, level=b.level))
    return tuple(out)


def make_records(
    *,
    source_type: SourceType,
    ctx: ImportContext,
    loc: dict[str, Any],
    text: str,
    ts: str,
    role: Role,
    structure: tuple[Block, ...] = (),
    max_len: int = MAX_TEXT,
) -> tuple[Record, ...]:
    """One record per document, or several (`loc["part"]`) when the text is longer than a record may hold."""
    if len(text) <= max_len:
        return (
            make_record(source_type=source_type, ctx=ctx, loc=loc, text=text, ts=ts, role=role, structure=structure),
        )
    return tuple(
        make_record(
            source_type=source_type,
            ctx=ctx,
            loc={**loc, "part": i},
            text=text[s:e],
            ts=ts,
            role=role,
            structure=_rebase(structure, s, e),
        )
        for i, (s, e) in enumerate(part_spans(text, max_len))
    )
