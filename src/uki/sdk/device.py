"""On-device operations behind the mobile SDK (Stage 3): import, ask, status, forget, and the night's inbox.

RAG works from the first import, before any night has trained: every imported file is parsed, PII-scrubbed with the
device salt and indexed at once. The raw file is kept in `<root>/inbox` only until a night has fully completed
(`purge_inbox`), because the night re-reads it to build the training delta; a file in which every record carried
secrets is not kept at all. File names are never stored: the inbox
file is named by a hash of its content, since names like "Переписка с Асель.txt" are personal data themselves.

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

from uki.core.errors import ErrorCode, UkiError
from uki.core.fsutil import atomic_write, read_capped
from uki.core.types import Record
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.ingest.limits import Limits
from uki.pii.scrub import ScrubContext, scrub
from uki.rag.index import RagIndex
from uki.runtime import nightio as io
from uki.runtime.adapters import AdapterStore, BaseSpec
from uki.runtime.decoding import DecodingConfig
from uki.runtime.night import PHASES

_EXT = re.compile(r"\.[a-z0-9]{1,8}")
_INBOX_NAME = re.compile(r"[0-9a-f]{16}\.[a-z0-9]{1,8}")
MAX_FILES_PER_IMPORT = 64
# Everything the device writes under its root; `forget` removes exactly this list and nothing else.
_OWNED = ("inbox", "rag.sqlite", "rag.sqlite-journal", "rag.sqlite-wal", "rag.sqlite-shm", "adapters", "work",
          "ckpt", "ledger.json", "morning.json", "night_state.json")  # fmt: skip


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


@dataclass(frozen=True)
class ImportSummary:
    files: int
    files_kept: int
    records: int
    records_dropped_secrets: int
    chunks_indexed: int
    chunks_skipped_secret: int
    issues: Mapping[str, int]


def _scrubbed(rec: Record, cfg: DeviceConfig) -> Record | None:
    role = rec.author.role if rec.author.role in ("user", "other") else "unknown"
    res = scrub(rec.text, ScrubContext(role, known_other_names=cfg.other_names, salt=cfg.salt))
    if res.dropped:
        return None
    return rec if res.text == rec.text else replace(rec, text=res.text, structure=())


def _inbox_name(name: str, data: bytes) -> str:
    ext = PurePath(name).suffix.lower()
    if not _EXT.fullmatch(ext):
        raise UkiError(ErrorCode.E_UNSUPPORTED)
    return hashlib.sha256(data).hexdigest()[:16] + ext


def import_files(cfg: DeviceConfig, files: Sequence[tuple[str, bytes]]) -> ImportSummary:
    """Parse, scrub and index each file; keep it for tonight's night only if it produced records."""
    if not 1 <= len(files) <= MAX_FILES_PER_IMPORT:
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"files": len(files)})
    cfg.inbox.mkdir(parents=True, exist_ok=True)
    issues: Counter[str] = Counter()
    kept = records = dropped = added = skipped = 0
    with RagIndex(str(cfg.rag_path)) as rag:
        for name, data in files:
            try:
                stored = _inbox_name(name, data)
            except UkiError as err:
                issues[err.code.value] += 1
                continue
            res = import_bytes(name, data, ImportContext(cfg.owner_id, f"inbox/{stored}", cfg.owner_names), cfg.limits)
            issues.update(i.code.value for i in res.issues)
            survived = 0
            for rec in res.records:
                clean = _scrubbed(rec, cfg)
                if clean is None:
                    dropped += 1
                    continue
                rep = rag.add_record(clean)
                added, skipped, survived = added + rep.added, skipped + rep.skipped_secret, survived + 1
            records += len(res.records)
            if survived:  # a file whose every record carried secrets is never kept raw on disk
                atomic_write(cfg.inbox / stored, data)
                kept += 1
    return ImportSummary(len(files), kept, records, dropped, added, skipped, dict(sorted(issues.items())))


@dataclass(frozen=True)
class Answer:
    record_id: str
    text: str
    score: float


def ask(cfg: DeviceConfig, query: str, k: int = 5) -> tuple[Answer, ...]:
    """Offline retrieval over the user's own scrubbed notes and chats (no model, no network)."""
    if not cfg.rag_path.exists():
        return ()
    with RagIndex(str(cfg.rag_path)) as rag:
        return tuple(Answer(h.record_id, h.text, h.score) for h in rag.search(query, k))


def night_inbox(cfg: DeviceConfig) -> tuple[tuple[str, bytes], ...]:
    """Snapshot of the inbox for `NightDeps.inbox` (sorted, so the night is reproducible)."""
    if not cfg.inbox.is_dir():
        return ()
    names = sorted(p.name for p in cfg.inbox.iterdir() if _INBOX_NAME.fullmatch(p.name))
    return tuple((n, read_capped(cfg.inbox / n, cfg.limits.max_file_bytes)) for n in names)


def purge_inbox(cfg: DeviceConfig, report: Mapping[str, Any], snapshot: Sequence[tuple[str, bytes]]) -> int:
    """After a night that completed all ten phases, delete the raw files it consumed (by content hash, so a file
    re-imported during the night survives). A night that stopped early keeps the inbox for the next window."""
    if list(report.get("completed", ())) != list(PHASES) or report.get("abort_reason") is not None:
        return 0
    removed = 0
    for name, data in snapshot:
        path = cfg.inbox / name
        if _INBOX_NAME.fullmatch(name) and path.is_file() and hashlib.sha256(path.read_bytes()).digest() == \
                hashlib.sha256(data).digest():  # fmt: skip
            path.unlink()
            removed += 1
    return removed


def status(cfg: DeviceConfig) -> dict[str, Any]:
    """Counts and closed codes for the app's home screen, and the decoding settings its runtime must use."""
    chunks = 0
    if cfg.rag_path.exists():
        with RagIndex(str(cfg.rag_path)) as rag:
            chunks = rag.count()
    inbox = len(night_inbox(cfg))
    last: dict[str, Any] | None = None
    if (cfg.root / "morning.json").exists():
        m = io.read_json(cfg.root / "morning.json")
        last = {k: m.get(k) for k in ("night_id", "mode", "decision", "scale", "reason", "adapter_in_service")}
    return {"rag_chunks": chunks, "inbox_files": inbox, "last_night": last, "decoding": cfg.decoding.as_dict()}


def undo_last_night(cfg: DeviceConfig) -> str | None:
    """Take the newest accepted adapter out of service (the "undo" button); returns the adapter now in service,
    None = the base model. Needs the adapter store to be configured."""
    if cfg.adapter_key is None or cfg.base is None:
        raise UkiError(ErrorCode.E_ADAPTER_INCOMPATIBLE)
    return AdapterStore(cfg.root / "adapters", cfg.adapter_key, cfg.base).undo()


def forget(cfg: DeviceConfig) -> int:
    """Right to be forgotten: remove every file the device wrote (data, index, adapters, ledger, reports).
    Returns the number of top-level entries removed. Files the SDK did not create are left alone."""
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
