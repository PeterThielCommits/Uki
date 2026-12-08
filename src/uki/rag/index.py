"""On-device lexical index: SQLite FTS5 (BM25), parameterized queries only, user text never in SQL.

Query terms are reduced to word characters, truncated to a stem prefix (Kazakh is agglutinative,
Russian is inflected) and quoted, so no FTS5 operator from the user can reach the parser.
Kazakh Latin/translit terms are expanded to Cyrillic, and both sides are folded to
Russian-keyboard letters (`kk_fold`), the way many users type Kazakh. Chunks with secret-class PII are never
indexed (decision Q5); callers are expected to pass scrubbed records, this is the second barrier.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from uki.lang.translit import latn_to_cyrl
from uki.pii.detect import SECRET_TYPES, detect_spans
from uki.rag.chunk import Chunk

_TERM = re.compile(r"\w+")
_MAX_TERMS = 32
_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5("
    "chunk_id UNINDEXED, record_id UNINDEXED, start UNINDEXED, end UNINDEXED, lang UNINDEXED, text UNINDEXED, folded,"
    " tokenize = 'unicode61 remove_diacritics 0')"
)


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    record_id: str
    start: int
    end: int
    text: str
    score: float


@dataclass(frozen=True)
class AddReport:
    added: int
    skipped_secret: int
    duplicates: int


_KK_FOLD = str.maketrans("әғқңөұүһі", "агкноууhи".replace("h", "х"))


def kk_fold(text: str) -> str:
    """Kazakh letters -> nearest Russian-keyboard letters: matches text typed without a Kazakh layout."""
    return text.lower().translate(_KK_FOLD)


def _stem(term: str) -> str:
    return term if len(term) <= 4 else term[: max(4, len(term) - 3)]


@dataclass(frozen=True)
class QueryConfig:
    """Query-side features; all on in production, switched off one by one in the M7 ablation."""

    stem: bool = True
    fold: bool = True
    translit: bool = True


def build_match(query: str, cfg: QueryConfig = QueryConfig()) -> str | None:  # noqa: B008 - frozen, immutable
    """FTS5 MATCH expression of quoted stem prefixes joined by OR; None if the query has no terms."""
    terms: list[str] = []
    for raw in _TERM.findall(query.lower())[:_MAX_TERMS]:
        variants = {raw}
        if cfg.translit and (raw.isascii() or any(c in "äğñöūüşı" for c in raw)):
            variants.add(latn_to_cyrl(raw)[0])
        folded = {kk_fold(v) if cfg.fold else v for v in variants}
        terms.extend(f'"{_stem(v)}"*' if cfg.stem else f'"{v}"' for v in sorted(folded) if v and "_" not in v)
    return " OR ".join(dict.fromkeys(terms)) or None


class RagIndex:
    """Repository over one SQLite file (or memory). Not thread-safe; one writer per device."""

    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path)
        self._db.execute(_SCHEMA)

    def add(self, chunks: Sequence[Chunk]) -> AddReport:
        added = secret = dup = 0
        with self._db:
            for c in chunks:
                if any(s.type in SECRET_TYPES for s in detect_spans(c.text)):
                    secret += 1
                    continue
                if self._db.execute("SELECT 1 FROM chunks WHERE chunk_id = ?", (c.id,)).fetchone():
                    dup += 1
                    continue
                self._db.execute(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (c.id, c.record_id, c.start, c.end, c.lang, c.text, kk_fold(c.text)),
                )
                added += 1
        return AddReport(added, secret, dup)

    def delete_record(self, record_id: str) -> int:
        with self._db:
            return self._db.execute("DELETE FROM chunks WHERE record_id = ?", (record_id,)).rowcount

    def count(self) -> int:
        return int(self._db.execute("SELECT count(*) FROM chunks").fetchone()[0])

    def search(self, query: str, k: int = 5, cfg: QueryConfig = QueryConfig()) -> tuple[Hit, ...]:  # noqa: B008
        if not 1 <= k <= 100:
            raise ValueError("k must be in [1, 100]")
        match = build_match(query, cfg)
        if match is None:
            return ()
        rows = self._db.execute(
            "SELECT chunk_id, record_id, start, end, text, bm25(chunks) FROM chunks WHERE chunks MATCH ?"
            " ORDER BY bm25(chunks) LIMIT ?",
            (match, k),
        ).fetchall()
        return tuple(Hit(r[0], r[1], int(r[2]), int(r[3]), r[4], -float(r[5])) for r in rows)

    def close(self) -> None:
        self._db.close()
