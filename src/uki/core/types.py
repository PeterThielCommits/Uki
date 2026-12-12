"""Frozen domain types (immutability rule). Validation on construction (input-validation rule)."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from uki.core.errors import ErrorCode, UkiError

SourceType = Literal["telegram", "whatsapp", "note", "pdf", "docx", "pptx", "txt", "md", "voice"]
Role = Literal["user", "other", "unknown"]
Primary = Literal["ru", "kk", "mixed", "other"]
Script = Literal["cyrl", "latn", "mixed", "translit"]
BlockKind = Literal["heading", "paragraph", "list_item", "table", "formula", "code", "quote"]

_ID_RE = re.compile(r"rec_[0-9a-f]{16}")  # fullmatch: no trailing newline
_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})?")  # fullmatch
MAX_TEXT = 200_000


def valid_ts(ts: str) -> bool:
    """ISO-8601 date-time (`Z` / offset / naive = UTC) that really exists on the calendar."""
    if not _TS_RE.fullmatch(ts):
        return False
    try:
        dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _frozen_map(m: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(m or {}))


@dataclass(frozen=True)
class Source:
    type: SourceType
    uri_hash: str
    loc: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "loc", _frozen_map(self.loc))


@dataclass(frozen=True)
class Author:
    role: Role
    id_hash: str | None = None


@dataclass(frozen=True)
class Lang:
    primary: Primary
    script: Script
    mixed_ratio: float | None = None


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    start: int
    end: int
    level: int | None = None


@dataclass(frozen=True)
class Record:
    id: str
    source: Source
    author: Author
    ts: str
    lang: Lang
    text: str
    structure: tuple[Block, ...] = ()
    meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not _ID_RE.fullmatch(self.id) or len(self.text) > MAX_TEXT or not valid_ts(self.ts):
            raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"text_len": len(self.text)})
        for b in self.structure:
            if not 0 <= b.start <= b.end <= len(self.text):
                raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"block_start": b.start, "block_end": b.end})
        object.__setattr__(self, "meta", _frozen_map(self.meta))
        object.__setattr__(self, "structure", tuple(self.structure))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "schema_version": 1,
            "source": {"type": self.source.type, "uri_hash": self.source.uri_hash, "loc": dict(self.source.loc)},
            "author": _drop_none({"role": self.author.role, "id_hash": self.author.id_hash}),
            "ts": self.ts,
            "lang": _drop_none(
                {"primary": self.lang.primary, "script": self.lang.script, "mixed_ratio": self.lang.mixed_ratio}
            ),
            "text": self.text,
        }
        if self.structure:
            out["structure"] = [_drop_none(vars(b)) for b in self.structure]
        if self.meta:
            out["meta"] = dict(self.meta)
        return out

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Record:
        src = d["source"]
        return Record(
            id=d["id"],
            source=Source(type=src["type"], uri_hash=src["uri_hash"], loc=src.get("loc") or {}),
            author=Author(**d["author"]),
            ts=d["ts"],
            lang=Lang(**d["lang"]),
            text=d["text"],
            structure=tuple(Block(**b) for b in d.get("structure", ())),
            meta=d.get("meta") or {},
        )


def _drop_none(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}
