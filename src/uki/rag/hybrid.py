"""Hybrid retrieval: BM25 (FTS5) + dense vectors, fused by Reciprocal Rank Fusion (Cormack et al., 2009).

Lexical search is exact on names, numbers and rare terms; a multilingual embedder matches paraphrases and morphology
that stem prefixes miss (Kazakh is agglutinative). RRF needs no score calibration between the two: each list
contributes 1 / (k + rank). The embedder is injected (`Embedder`), so the core stays free of torch and the device
port plugs in its own runtime (Core ML / NNAPI / ONNX). Vectors are stored L2-normalised as float32 next to the
SQLite index; deleting a record deletes its vectors (right to be forgotten).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from uki.core.errors import ErrorCode, UkiError
from uki.core.fsutil import atomic_write, read_capped
from uki.lang.kk_restore import KK_LETTERS, KkRestorer
from uki.lang.langid import detect_one
from uki.lang.translit import informal_latn_to_cyrl, latn_to_cyrl
from uki.rag.index import Hit, QueryConfig, RagIndex

Kind = Literal["query", "passage"]
RRF_K = 60
_MAX_VECTORS_BYTES = 512 * 1024 * 1024


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str], kind: Kind) -> npt.NDArray[np.float32]: ...


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked id lists; ties broken by first appearance so the result is deterministic."""
    if k < 1:
        raise ValueError("k must be >= 1")
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(dict.fromkeys(ranking)):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank + 1)
    order = {cid: i for i, cid in enumerate(dict.fromkeys(c for r in rankings for c in r))}
    return sorted(score.items(), key=lambda kv: (-kv[1], order[kv[0]]))


def dense_query(query: str, restorer: KkRestorer | None = None) -> str:
    """The query as the embedder should see it: Latin-typed Kazakh/Russian is read back into Cyrillic first.

    Multilingual embedders learned Kazakh and Russian from Cyrillic text; "kitaphanaga" or "Qazaqstan" lands far from
    "кітапханаға"/"Қазақстан" in their space. The lexical side already ORs the Cyrillic readings (ADR-0017); the dense
    side gets one reading: Latin-2021 when Kazakh diacritics are present, keyboard translit otherwise. Text that is
    Cyrillic, or Latin but neither language (English, code), is passed through unchanged.

    With a `restorer` (ADR-0034), Kazakh that has no Kazakh letters — typed on a Russian keyboard, or keyboard translit
    read back, which loses them too, or Latin-2021, which writes и and й alike — gets its letters back from the user's
    own corpus before embedding. Keyboard text
    is restored when langid says Kazakh or the restorer's own vocabulary does (`looks_kazakh`).
    """
    r = detect_one(query)
    if r.script == "latn" and r.primary == "kk":
        cyr = latn_to_cyrl(query)[0]  # Latin-2021 writes и and й alike as "i": the restorer tells them apart
        return restorer.restore(cyr, translit=True) if restorer is not None else cyr
    if r.script == "translit":
        cyr = informal_latn_to_cyrl(query)
        return restorer.restore(cyr, translit=True) if restorer is not None and r.primary == "kk" else cyr
    no_kk_letters = not any(c in KK_LETTERS for c in query.lower())
    if restorer is not None and no_kk_letters and (r.primary == "kk" or restorer.looks_kazakh(query)):
        return restorer.restore(query)
    return query


def _normalise(v: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    if v.ndim != 2 or not np.isfinite(v).all():
        raise UkiError(ErrorCode.E_BACKEND_ERROR)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.where(norm == 0, 1.0, norm)).astype(np.float32)


@dataclass(frozen=True)
class DenseIndex:
    """Immutable: `add` / `delete_record` return a new index."""

    dim: int
    ids: tuple[str, ...] = ()
    records: tuple[str, ...] = ()
    vectors: npt.NDArray[np.float32] | None = None

    def add(self, chunk_ids: Sequence[str], record_ids: Sequence[str], vecs: npt.NDArray[np.float32]) -> DenseIndex:
        if len(chunk_ids) != len(record_ids) or vecs.shape != (len(chunk_ids), self.dim):
            raise UkiError(ErrorCode.E_SCHEMA_INVALID)
        seen, keep = set(self.ids), []
        for i, c in enumerate(chunk_ids):  # one slot per chunk id, also within this batch
            if c not in seen:
                seen.add(c)
                keep.append(i)
        if not keep:
            return self
        new = _normalise(vecs[keep].astype(np.float32))
        stacked = new if self.vectors is None else np.vstack([self.vectors, new])
        return DenseIndex(self.dim, self.ids + tuple(chunk_ids[i] for i in keep),
                          self.records + tuple(record_ids[i] for i in keep), stacked)  # fmt: skip

    def delete_record(self, record_id: str) -> DenseIndex:
        keep = [i for i, r in enumerate(self.records) if r != record_id]
        vecs = None if self.vectors is None or not keep else self.vectors[keep]
        return DenseIndex(self.dim, tuple(self.ids[i] for i in keep), tuple(self.records[i] for i in keep), vecs)

    def search(self, query_vec: npt.NDArray[np.float32], k: int) -> list[str]:
        if self.vectors is None:
            return []
        q = _normalise(query_vec.reshape(1, -1).astype(np.float32))[0]
        sims = self.vectors @ q
        top = np.argsort(-sims, kind="stable")[:k]
        return [self.ids[i] for i in top]

    def save(self, path: Path) -> None:
        meta = {"dim": self.dim, "ids": list(self.ids), "records": list(self.records)}
        vecs = np.zeros((0, self.dim), np.float32) if self.vectors is None else self.vectors
        raw = vecs.astype("<f4", copy=False).tobytes()
        meta["vectors_sha256"] = hashlib.sha256(raw).hexdigest()
        atomic_write(path.with_suffix(".json"), json.dumps(meta).encode())
        atomic_write(path.with_suffix(".f32"), raw)

    @staticmethod
    def load(path: Path) -> DenseIndex:
        try:
            meta = json.loads(read_capped(path.with_suffix(".json"), 64 * 1024 * 1024))
            raw = read_capped(path.with_suffix(".f32"), _MAX_VECTORS_BYTES)
            dim, chunks, records = meta["dim"], meta["ids"], meta["records"]
            if (
                type(dim) is not int or dim <= 0
                or not isinstance(chunks, list) or not isinstance(records, list)
                or not all(isinstance(item, str) and item for group in (chunks, records) for item in group)
                or len(set(chunks)) != len(chunks)
                or len(records) != len(chunks) or len(raw) != 4 * dim * len(chunks)
                or ("vectors_sha256" in meta and meta["vectors_sha256"] != hashlib.sha256(raw).hexdigest())
            ):
                raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT)
            ids, recs = tuple(chunks), tuple(records)
            vecs = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(len(ids), dim)
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT) from None
        if not np.isfinite(vecs).all():
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT)
        return DenseIndex(dim, ids, recs, vecs if ids else None)


class HybridRetriever:
    """BM25 top-`depth` and dense top-`depth`, fused by RRF; returns the same `Hit`s as `RagIndex.search`."""

    def __init__(self, lexical: RagIndex, dense: DenseIndex, embedder: Embedder, depth: int = 50,
                 restorer: KkRestorer | None = None) -> None:  # fmt: skip
        if embedder.dim != dense.dim or not 1 <= depth <= 100:
            raise ValueError("embedder/index dim mismatch or depth outside [1, 100]")
        self._lex, self._dense, self._emb, self._depth = lexical, dense, embedder, depth
        self._restorer = restorer

    def search(self, query: str, k: int = 5, cfg: QueryConfig = QueryConfig()) -> tuple[Hit, ...]:  # noqa: B008
        if not 1 <= k <= 100:
            raise ValueError("k must be in [1, 100]")
        lex = self._lex.search(query, k=self._depth, cfg=cfg)
        dense = (self._dense.search(self._emb.embed([dense_query(query[:1024], self._restorer)], "query")[0], self._depth)
                 if query.strip() else [])  # fmt: skip
        fused = rrf([[h.chunk_id for h in lex], dense])
        by_id = {h.chunk_id: h for h in lex} | {h.chunk_id: h for h in self._lex.get(c for c, _ in fused)}
        found = [(c, s) for c, s in fused if c in by_id][:k]  # cut after dropping ids the lexical index no longer has
        return tuple(Hit(by_id[c].chunk_id, by_id[c].record_id, by_id[c].start, by_id[c].end, by_id[c].text, s)
                     for c, s in found)  # fmt: skip
