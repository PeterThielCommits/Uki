"""On-device operations behind the mobile SDK (Stage 3): import, ask, status, forget, and the night's inbox.

RAG works from the first import, before any night has trained: every imported file is parsed, PII-scrubbed with the
device salt and indexed at once. The raw file is kept in `<root>/inbox` only until a night has fully completed
(`purge_inbox`), because the night re-reads it to build the training delta; a file in which every record carried
secrets is not kept at all. File names are never stored: the inbox
file is named by a hash of its content, since names like "Переписка с Асель.txt" are personal data themselves.

With an `embedder` in `DeviceConfig` (ADR-0035), `ask` is the hybrid retriever of ADR-0024 with the Kazakh letter
restorer of ADR-0034: BM25 and dense vectors fused by RRF, the dense query restored from the user's own Kazakh texts.
The dense index is kept in step with the lexical one on every import, so an import that failed half-way, a device that
indexed files before it had an embedder, a dense pair torn by a crash, or an embedder of another dimension (or another
`embedder_id`) is caught up by the next import. Without an embedder
`ask` is BM25 alone, as before.

Everything returned is counts, closed codes or the user's own scrubbed text for the user's own screen; nothing here
opens a socket (I-1).
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath
from typing import Any

import numpy as np

from uki.core.errors import ErrorCode, UkiError
from uki.core.fsutil import atomic_write, read_capped
from uki.core.types import Record
from uki.ingest.base import ImportContext, ImportIssue, ImportResult
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.lang.kk_restore import KkRestorer
from uki.pii.scrub import ScrubContext, ScrubResult, scrub
from uki.rag.hybrid import DenseIndex, Embedder, HybridRetriever
from uki.rag.index import RagIndex
from uki.runtime import nightio as io
from uki.runtime.adapters import AdapterStore, BaseSpec
from uki.runtime.context import Packed, Turn, pack
from uki.runtime.decoding import DecodingConfig
from uki.runtime.night import PHASES

_EXT = re.compile(r"\.[a-z0-9]{1,8}")
_INBOX_NAME = re.compile(r"[0-9a-f]{16}\.[a-z0-9]{1,8}")
MAX_FILES_PER_IMPORT = 64
EMBED_BATCH = 64  # chunks per embedder call: bounds peak memory on the phone, not the result
# Everything the device writes under its root; `forget` removes exactly this list and nothing else.
_OWNED = ("inbox", "rag.sqlite", "rag.sqlite-journal", "rag.sqlite-wal", "rag.sqlite-shm", "adapters", "work",
          "ckpt", "ledger.json", "morning.json", "night_state.json", "dense.json", "dense.f32", "dense.model")  # fmt: skip


@dataclass(frozen=True)
class DeviceConfig:
    root: Path
    owner_id: str | None
    salt: bytes = field(repr=False)  # the same device-local secret the night uses: identical surrogates in RAG
    other_names: tuple[str, ...] = ()
    limits: Limits = Limits()
    owner_names: tuple[str, ...] = ()  # how WhatsApp exports name the owner (display name, phone); never guessed
    adapter_key: bytes | None = field(default=None, repr=False)  # the night's adapter-store HMAC key (for `undo`)
    base: BaseSpec | None = None
    decoding: DecodingConfig = DecodingConfig()  # how the app's runtime decodes answers (ADR-0029)
    embedder: Embedder | None = field(default=None, repr=False, compare=False)  # on-device runtime; None = BM25 only
    embedder_id: str | None = None  # model and revision of `embedder`; vectors of another id are rebuilt, not mixed

    def __post_init__(self) -> None:
        if len(self.salt) < 16:
            raise ValueError("salt must be >= 16 bytes")
        if self.adapter_key is not None and len(self.adapter_key) < 32:
            raise ValueError("adapter_key must be >= 32 bytes")

    @property
    def inbox(self) -> Path:
        return self.root / "inbox"

    @property
    def rag_path(self) -> Path:
        return self.root / "rag.sqlite"

    @property
    def dense_path(self) -> Path:
        """Stem of the dense index: `dense.json` (ids) and `dense.f32` (vectors), see `DenseIndex.save`."""
        return self.root / "dense"


@dataclass(frozen=True)
class ImportSummary:
    files: int
    files_kept: int
    records: int
    records_dropped_secrets: int
    chunks_indexed: int
    chunks_skipped_secret: int
    issues: Mapping[str, int]
    chunks_embedded: int = 0  # new dense vectors written by this import (0 without an embedder)


@dataclass(frozen=True)
class FilePreview:
    """Counts for one input, including detections in records that will be dropped."""

    records: int
    records_dropped_secrets: int
    would_keep_original: bool
    detections: Mapping[str, int]
    issues: Mapping[str, int]


def _scrub_record(rec: Record, cfg: DeviceConfig) -> ScrubResult:
    role = rec.author.role if rec.author.role in ("user", "other") else "unknown"
    return scrub(rec.text, ScrubContext(role, known_other_names=cfg.other_names, salt=cfg.salt))


def _inbox_name(name: str, data: bytes) -> str:
    ext = PurePath(name).suffix.lower()
    if not _EXT.fullmatch(ext):
        raise UkiError(ErrorCode.E_UNSUPPORTED)
    return hashlib.sha256(data).hexdigest()[:16] + ext


def _check_batch(files: Sequence[tuple[str, bytes]]) -> None:
    if not 1 <= len(files) <= MAX_FILES_PER_IMPORT:
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"files": len(files)})


def _parse_file(cfg: DeviceConfig, name: str, data: bytes) -> tuple[str | None, ImportResult]:
    try:
        stored = _inbox_name(name, data)
    except UkiError as err:
        return None, ImportResult(issues=(ImportIssue(err.code),))
    ctx = ImportContext(cfg.owner_id, f"inbox/{stored}", cfg.owner_names)
    return stored, import_bytes(name, data, ctx, cfg.limits)


def _preview_file(cfg: DeviceConfig, name: str, data: bytes) -> FilePreview:
    _, parsed = _parse_file(cfg, name, data)
    detections: Counter[str] = Counter()
    dropped = 0
    for rec in parsed.records:
        result = _scrub_record(rec, cfg)
        detections.update(result.counts)
        dropped += int(result.dropped)
    issues = Counter(issue.code.value for issue in parsed.issues)
    count = len(parsed.records)
    return FilePreview(count, dropped, count > dropped, dict(sorted(detections.items())), dict(sorted(issues.items())))


def preview_files(cfg: DeviceConfig, files: Sequence[tuple[str, bytes]]) -> tuple[FilePreview, ...]:
    """Preview import decisions in input order without touching storage, the index or the embedder."""
    _check_batch(files)
    return tuple(_preview_file(cfg, name, data) for name, data in files)


def import_files(cfg: DeviceConfig, files: Sequence[tuple[str, bytes]]) -> ImportSummary:
    """Parse, scrub and index each file; keep it for tonight's night only if it produced records."""
    _check_batch(files)
    cfg.inbox.mkdir(parents=True, exist_ok=True)
    issues: Counter[str] = Counter()
    kept = records = dropped = added = skipped = 0
    with RagIndex(str(cfg.rag_path)) as rag:
        for name, data in files:
            stored, res = _parse_file(cfg, name, data)
            issues.update(i.code.value for i in res.issues)
            survived = 0
            for rec in res.records:
                result = _scrub_record(rec, cfg)
                if result.dropped:
                    dropped += 1
                    continue
                clean = rec if result.text == rec.text else replace(rec, text=result.text, structure=())
                rep = rag.add_record(clean)
                added, skipped, survived = added + rep.added, skipped + rep.skipped_secret, survived + 1
            records += len(res.records)
            if survived and stored is not None:  # a file whose every record carried secrets is never kept raw on disk
                atomic_write(cfg.inbox / stored, data)
                kept += 1
        embedded = _sync_dense(cfg, rag)
    return ImportSummary(len(files), kept, records, dropped, added, skipped, dict(sorted(issues.items())), embedded)


_DENSE: dict[str, tuple[tuple[int, ...], DenseIndex]] = {}


def _load_dense(cfg: DeviceConfig) -> DenseIndex | None:
    """The stored dense index if it matches the configured embedder; None when there is none or it is stale: another
    dimension, another `embedder_id`, or a `.json` / `.f32` pair torn by a crash between its two writes.
    Kept in memory per device root until a file changes, so a question does not re-read every vector."""
    meta, vecs, model = (cfg.dense_path.with_suffix(s) for s in (".json", ".f32", ".model"))
    if cfg.embedder is None or not meta.exists() or not vecs.exists():
        return None
    if cfg.embedder_id is not None:
        expected = cfg.embedder_id.encode()
        try:
            if read_capped(model, len(expected)) != expected:
                return None
        except UkiError:
            return None
    m, v = meta.stat(), vecs.stat()
    stamp = (m.st_ino, m.st_mtime_ns, m.st_size, v.st_ino, v.st_mtime_ns, v.st_size)  # atomic_write: new inode
    cached = _DENSE.get(str(cfg.dense_path))
    if cached is None or cached[0] != stamp:
        try:
            cached = (stamp, DenseIndex.load(cfg.dense_path))
        except UkiError:  # torn or corrupt: treated as absent, so the next import rebuilds it
            _DENSE.pop(str(cfg.dense_path), None)
            return None
        _DENSE[str(cfg.dense_path)] = cached
    return cached[1] if cached[1].dim == cfg.embedder.dim else None


def _save_dense(cfg: DeviceConfig, dense: DenseIndex) -> None:
    """The model id is removed first and written last: a crash at any point leaves no id, or the old one, next to the
    new vectors, so with an `embedder_id` they are rebuilt rather than trusted."""
    model = cfg.dense_path.with_suffix(".model")
    model.unlink(missing_ok=True)
    dense.save(cfg.dense_path)
    if cfg.embedder_id is not None:
        atomic_write(model, cfg.embedder_id.encode())


def _sync_dense(cfg: DeviceConfig, rag: RagIndex) -> int:
    """Make the dense index cover exactly the lexical chunks: drop vectors of records no longer indexed, embed the
    chunks that have none. Idempotent; a different embedder dimension rebuilds from scratch. Returns vectors added."""
    if cfg.embedder is None:
        return 0
    dense = _load_dense(cfg) or DenseIndex(cfg.embedder.dim)
    lexical = rag.chunk_ids()
    live_records = {r for _, r in lexical}
    changed = False
    for rid in dict.fromkeys(r for r in dense.records if r not in live_records):
        dense, changed = dense.delete_record(rid), True
    have = set(dense.ids)
    missing = [(c, r) for c, r in lexical if c not in have]
    parts = []
    for i in range(0, len(missing), EMBED_BATCH):
        batch = missing[i : i + EMBED_BATCH]
        hits = {h.chunk_id: h.text for h in rag.get(c for c, _ in batch)}
        parts.append(np.asarray(cfg.embedder.embed([hits[c] for c, _ in batch], "passage"), np.float32))
    if parts:  # stacked once: adding batch by batch would copy the growing matrix for every batch
        dense, changed = dense.add([c for c, _ in missing], [r for _, r in missing], np.vstack(parts)), True
    if changed or _load_dense(cfg) is None:
        _save_dense(cfg, dense)
    return len(missing)


_RESTORERS: dict[str, tuple[tuple[int, ...], KkRestorer]] = {}


def _restorer(cfg: DeviceConfig, rag: RagIndex) -> KkRestorer:
    """The letter restorer learned from the user's own indexed texts, rebuilt whenever the index file has been
    written since (one per device root; training is seconds on a large index, so it is not repeated per question)."""
    st = cfg.rag_path.stat()
    key, stamp = str(cfg.rag_path), (st.st_ino, st.st_mtime_ns, st.st_size, rag.count())
    cached = _RESTORERS.get(key)
    if cached is None or cached[0] != stamp:
        cached = (stamp, KkRestorer.from_texts(rag.iter_texts()))
        _RESTORERS[key] = cached
    return cached[1]


@dataclass(frozen=True)
class Answer:
    record_id: str
    text: str
    score: float


def ask(cfg: DeviceConfig, query: str, k: int = 5) -> tuple[Answer, ...]:
    """Offline retrieval over the user's own scrubbed notes and chats (no network): hybrid with the letter restorer
    when an embedder is configured and its index is in step, BM25 otherwise. Scores are BM25 or RRF, both > 0."""
    if not cfg.rag_path.exists():
        return ()
    with RagIndex(str(cfg.rag_path)) as rag:
        dense = _load_dense(cfg)
        if cfg.embedder is not None and dense is not None:
            hits = HybridRetriever(rag, dense, cfg.embedder, restorer=_restorer(cfg, rag)).search(query, k)
        else:
            hits = rag.search(query, k)
        return tuple(Answer(h.record_id, h.text, h.score) for h in hits)


@dataclass(frozen=True)
class Context:
    """The pieces of the prompt for one answer (ADR-0042): retrieved notes that fit, which history turns to keep."""

    notes: tuple[Answer, ...]  # kept notes, best rank first
    packed: Packed


def context(
    cfg: DeviceConfig, query: str, history: Sequence[Turn], *, window: int, system: str = "", k: int = 5
) -> Context:
    """Retrieve notes for `query` and fit them, the conversation and the answer's `max_new_tokens` (from
    `cfg.decoding`) into the runtime's `window`. E_BUDGET_EXCEEDED when the question alone does not fit."""
    hits = ask(cfg, query, k)
    packed = pack(system, history, query, [h.text for h in hits], window=window,
                  max_new_tokens=cfg.decoding.max_new_tokens)  # fmt: skip
    return Context(tuple(hits[i] for i in packed.chunks), packed)


def _inbox_names(cfg: DeviceConfig) -> list[str]:
    if not cfg.inbox.is_dir():
        return []
    return sorted(p.name for p in cfg.inbox.iterdir() if _INBOX_NAME.fullmatch(p.name))


def night_inbox(cfg: DeviceConfig) -> tuple[tuple[str, bytes], ...]:
    """Snapshot of the inbox for `NightDeps.inbox` (sorted, so the night is reproducible)."""
    return tuple((n, read_capped(cfg.inbox / n, cfg.limits.max_file_bytes)) for n in _inbox_names(cfg))


def purge_inbox(cfg: DeviceConfig, report: Mapping[str, Any], snapshot: Sequence[tuple[str, bytes]]) -> int:
    """After a night that completed all ten phases, delete the raw files it consumed (by content hash, so a file
    re-imported during the night survives). A night that stopped early keeps the inbox for the next window."""
    if list(report.get("completed", ())) != list(PHASES) or report.get("abort_reason") is not None:
        return 0
    removed = 0
    for name, data in snapshot:
        path = cfg.inbox / name
        if not _INBOX_NAME.fullmatch(name):
            continue
        try:
            current = read_capped(path, len(data))
        except UkiError:  # removed, replaced or no longer a regular file
            continue
        if current == data:
            path.unlink()
            removed += 1
    return removed


def status(cfg: DeviceConfig) -> dict[str, Any]:
    """Counts and closed codes for the app's home screen, and the decoding settings its runtime must use."""
    chunks = 0
    if cfg.rag_path.exists():
        with RagIndex(str(cfg.rag_path)) as rag:
            chunks = rag.count()
    dense = _load_dense(cfg)
    vectors = 0 if dense is None else len(dense.ids)
    inbox = len(_inbox_names(cfg))
    last: dict[str, Any] | None = None
    if (cfg.root / "morning.json").exists():
        m = io.read_json(cfg.root / "morning.json")
        last = {k: m.get(k) for k in ("night_id", "mode", "decision", "scale", "reason", "adapter_in_service")}
    return {"rag_chunks": chunks, "inbox_files": inbox, "last_night": last, "decoding": cfg.decoding.as_dict(),
            "retrieval": "hybrid" if dense is not None else "bm25", "dense_chunks": vectors}  # fmt: skip


def undo_last_night(cfg: DeviceConfig) -> str | None:
    """Take the newest accepted adapter out of service (the "undo" button); returns the adapter now in service,
    None = the base model. Needs the adapter store to be configured."""
    if cfg.adapter_key is None or cfg.base is None:
        raise UkiError(ErrorCode.E_ADAPTER_INCOMPATIBLE)
    return AdapterStore(cfg.root / "adapters", cfg.adapter_key, cfg.base).undo()


def forget(cfg: DeviceConfig) -> int:
    """Right to be forgotten: remove every file the device wrote (data, index, adapters, ledger, reports).
    Returns the number of top-level entries removed. Files the SDK did not create are left alone. What was learned
    from the user's texts in memory (letter restorer, loaded vectors) is dropped too."""
    _RESTORERS.pop(str(cfg.rag_path), None)
    _DENSE.pop(str(cfg.dense_path), None)
    removed = 0
    for name in _OWNED:
        path = cfg.root / name
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            continue
        removed += 1
    return removed
