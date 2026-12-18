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
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from uki.core.types import Record
from uki.lang.kk_stem import kk_stem
from uki.lang.langid import detect_one
from uki.lang.translit import informal_latn_to_cyrl, latn_to_cyrl
from uki.pii.detect import SECRET_TYPES, detect_spans
from uki.rag.chunk import Chunk, chunk_record

_TERM = re.compile(r"\w+")
_STOP = frozenset(
    [
        "на",
        "по",
        "за",
        "не",
        "из",
        "от",
        "до",
        "же",
        "бы",
        "ли",
        "да",
        "ну",
        "то",
        "во",
        "со",
        "ко",
        "об",
        "что",
        "как",
        "это",
        "мен",
        "пен",
        "бен",
        "да",
        "де",
        "та",
        "те",
        "ма",
        "ме",
        "ба",
        "бе",
        "және",
        "бұл",
        "осы",
    ]
)
# Kazakh question words and postpositions (ADR-0031): every question has one, so they match half the index and
# push the content words down. Checked after folding and transliteration, so "qai", "kai" and "кай" go as well.
_KK_QUESTION = frozenset(
    ["қай", "қайсы", "қандай", "кім", "не", "неше", "нешінші", "қашан", "қалай", "қанша", "неге", "неліктен",
     "қайда", "қайдан", "па", "пе", "үшін", "туралы", "бойынша", "сияқты"]
)  # fmt: skip
_MAX_TERMS, _MAX_QUERY_CHARS, _MAX_TERM_CHARS, _MIN_TERM_CHARS = 32, 1024, 64, 2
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


_KK_FOLD = str.maketrans("әғқңөұүһіёЁ", "агкноуухиеЕ")  # ә→а ғ→г қ→к ң→н ө→о ұ→у ү→у һ→х і→и, ё→е


def kk_fold(text: str) -> str:
    """Kazakh letters -> nearest Russian-keyboard letters, ё -> е: matches text typed without those keys.
    NFC first: decomposed text (macOS files: й as и + U+0306) would otherwise never match an NFC query."""
    return unicodedata.normalize("NFC", text).lower().translate(_KK_FOLD)


_KK_LETTERS = frozenset("әғқңөұүһі")
_KK_QUESTION_FOLDED = frozenset(
    f for w in _KK_QUESTION for f in (kk_fold(w), kk_fold(w).replace("й", "и"))
)  # Latin "qai" reads back as "қаи"


def _stem(term: str) -> str:
    return term if len(term) <= 4 else term[: max(4, len(term) - 3)]


@dataclass(frozen=True)
class QueryConfig:
    """Query-side features; all on in production, switched off one by one in the M7 ablation."""

    stem: bool = True
    fold: bool = True
    translit: bool = True
    kk_morph: bool = True  # Kazakh queries: also the root after peeling suffixes (ADR-0031)


def build_match(query: str, cfg: QueryConfig = QueryConfig()) -> str | None:  # noqa: B008 - frozen, immutable
    """FTS5 MATCH expression of quoted stem prefixes joined by OR; None if the query has no terms."""
    terms: list[str] = []
    raws = [
        t[:_MAX_TERM_CHARS]
        for t in _TERM.findall(unicodedata.normalize("NFC", query[:_MAX_QUERY_CHARS]).lower())
        if len(t) >= _MIN_TERM_CHARS and t not in _STOP
    ]
    kazakh = cfg.kk_morph and detect_one(query[:_MAX_QUERY_CHARS]).primary == "kk"
    for raw in raws[:_MAX_TERMS]:
        variants = {raw}
        if cfg.translit and (raw.isascii() or any(c in "äğñöūüşı" for c in raw)):
            variants.add(latn_to_cyrl(raw)[0])  # Kazakh Latin-2021
            if raw.isascii():
                variants.add(informal_latn_to_cyrl(raw))  # keyboard translit: sh/ch/zh/kh/ya, Kazakh without diacritics
        if kazakh and cfg.fold and not any(c in _KK_LETTERS for c in raw) and "ы" in raw:
            variants.add(raw.replace("ы", "и"))  # і typed as ы on a Russian keyboard; the index folds і to и (ADR-0033)
        folded = {kk_fold(v) if cfg.fold else v for v in variants}
        if kazakh and folded & _KK_QUESTION_FOLDED:
            continue
        for v in sorted(folded):
            if not v or "_" in v:
                continue
            if not cfg.stem:
                terms.append(f'"{v}"')
                continue
            terms.append(f'"{_stem(v)}"*')
            if kazakh:  # the root reaches the other case forms; the M7 prefix above keeps exact forms ranked first
                terms.append(f'"{kk_stem(v)}"*')
    return " OR ".join(dict.fromkeys(terms)) or None


class RagIndex:
    """Repository over one SQLite file (or memory). Not thread-safe; one writer per device."""

    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path)
        try:
            self._db.execute("PRAGMA secure_delete = ON")  # deleted pages are zeroed (right to be forgotten)
            with self._db:
                self._db.execute(_SCHEMA)
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS chunk_ids (chunk_id TEXT PRIMARY KEY, record_id TEXT NOT NULL)"
                )
                self._db.execute("CREATE INDEX IF NOT EXISTS chunk_ids_rec ON chunk_ids(record_id)")
                self._db.execute("INSERT INTO chunks(chunks, rank) VALUES ('secure-delete', 1)")
        except BaseException:
            self._db.close()  # a corrupt or foreign file must not leave the handle (and its file lock) behind
            raise

    def __enter__(self) -> RagIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def add_record(self, record: Record, max_tokens: int = 300, overlap: float = 0.15) -> AddReport:
        """Index one (already scrubbed) record. Secrets are located on the *whole* text first, so a secret
        split by a chunk boundary still removes every chunk that touches it."""
        secrets = [s for s in detect_spans(record.text) if s.type in SECRET_TYPES]
        chunks = chunk_record(record, max_tokens=max_tokens, overlap=overlap)
        # Both lists are in source order. A secret can intersect several overlapping chunks.
        keep = []
        first = 0
        for chunk in chunks:
            while first < len(secrets) and secrets[first].end <= chunk.start:
                first += 1
            if first == len(secrets) or secrets[first].start >= chunk.end:
                keep.append(chunk)
        report = self._add_chunks(keep)
        return AddReport(report.added, report.skipped_secret + len(chunks) - len(keep), report.duplicates)

    def _add_chunks(self, chunks: Sequence[Chunk]) -> AddReport:
        added = secret = dup = 0
        with self._db:
            for c in chunks:
                if any(s.type in SECRET_TYPES for s in detect_spans(c.text)):
                    secret += 1
                    continue
                if self._db.execute("SELECT 1 FROM chunk_ids WHERE chunk_id = ?", (c.id,)).fetchone():
                    dup += 1
                    continue
                self._db.execute("INSERT INTO chunk_ids VALUES (?, ?)", (c.id, c.record_id))
                self._db.execute(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (c.id, c.record_id, c.start, c.end, c.lang, c.text, kk_fold(c.text)),
                )
                added += 1
        return AddReport(added, secret, dup)

    def delete_record(self, record_id: str) -> int:
        with self._db:
            self._db.execute("DELETE FROM chunk_ids WHERE record_id = ?", (record_id,))
            n = self._db.execute("DELETE FROM chunks WHERE record_id = ?", (record_id,)).rowcount
        return int(n)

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
            (match, 4 * k),  # headroom for the duplicates dropped below
        ).fetchall()
        hits: list[Hit] = []
        texts: set[str] = set()
        for r in rows:  # the same passage in two files (two versions of one deck) is one answer, not two
            if r[4] in texts:
                continue
            texts.add(r[4])
            hits.append(Hit(r[0], r[1], int(r[2]), int(r[3]), r[4], -float(r[5])))
            if len(hits) == k:
                break
        return tuple(hits)

    def get(self, chunk_ids: Iterable[str]) -> tuple[Hit, ...]:
        """Chunks by id (unknown ids are skipped), score 0; for fusion with another ranking."""
        out = []
        for cid in dict.fromkeys(chunk_ids):
            r = self._db.execute(
                "SELECT chunk_id, record_id, start, end, text FROM chunks WHERE chunk_id = ?", (cid,)
            ).fetchone()
            if r:
                out.append(Hit(r[0], r[1], int(r[2]), int(r[3]), r[4], 0.0))
        return tuple(out)

    def chunk_ids(self) -> tuple[tuple[str, str], ...]:
        """Every indexed (chunk_id, record_id) in insertion order: what a dense index must cover, nothing more."""
        rows = self._db.execute("SELECT chunk_id, record_id FROM chunk_ids ORDER BY rowid").fetchall()
        return tuple((str(r[0]), str(r[1])) for r in rows)

    def iter_texts(self) -> Iterator[str]:
        """Chunk texts in insertion order, streamed (the restorer learns from them without loading a copy)."""
        for (text,) in self._db.execute("SELECT text FROM chunks ORDER BY rowid"):
            yield str(text)

    def chunks_of(self, record_id: str) -> tuple[Hit, ...]:
        """Indexed chunks of one record in text order (to embed them for the dense index)."""
        rows = self._db.execute(
            "SELECT chunk_id, record_id, start, end, text FROM chunks WHERE record_id = ? ORDER BY start", (record_id,)
        ).fetchall()
        return tuple(Hit(r[0], r[1], int(r[2]), int(r[3]), r[4], 0.0) for r in rows)

    def close(self) -> None:
        self._db.close()
