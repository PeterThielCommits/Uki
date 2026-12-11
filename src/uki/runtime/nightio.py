"""Night work files (8.8): what one phase hands to the next, on disk, so a killed night resumes at any phase.

Everything here lives in the device-local night directory and is deleted at CLEANUP, except the ledger of ingested
records, which keeps salted hashes of record ids only (no text). A work file that does not parse is
E_DATASET_INVALID: a closed code, never the content.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from uki.core.errors import ErrorCode, UkiError
from uki.core.fsutil import atomic_write, read_capped
from uki.core.types import Record
from uki.dataset.types import Example, Msg
from uki.pii.detect import detect_spans

MAX_WORK_BYTES = 1 << 30
MAX_LEDGER_BYTES = 64 << 20


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def read_json(path: Path, max_bytes: int = MAX_WORK_BYTES) -> Any:
    try:
        return json.loads(read_capped(path, max_bytes))
    except (UkiError, ValueError, RecursionError):
        raise UkiError(ErrorCode.E_DATASET_INVALID) from None


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
    atomic_write(path, body.encode("utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        text = read_capped(path, MAX_WORK_BYTES).decode("utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except (UkiError, ValueError, RecursionError):
        raise UkiError(ErrorCode.E_DATASET_INVALID) from None
    if not all(isinstance(r, dict) for r in rows):
        raise UkiError(ErrorCode.E_DATASET_INVALID)
    return rows


def records_from(rows: Sequence[Mapping[str, Any]]) -> list[Record]:
    try:
        return [Record.from_dict(r) for r in rows]
    except (UkiError, KeyError, TypeError, ValueError):
        raise UkiError(ErrorCode.E_DATASET_INVALID) from None


def example_row(e: Example) -> dict[str, Any]:
    return {"kind": e.kind, "lang": e.lang, "messages": [[m.role, m.content, m.train] for m in e.messages],
            "source_ref": list(e.source_ref), "quality": dict(e.quality), "conversation": e.conversation}  # fmt: skip


def example_from(row: Mapping[str, Any]) -> Example:
    try:
        msgs = tuple(Msg(str(r), str(c), bool(t)) for r, c, t in row["messages"])  # type: ignore[arg-type]
        return Example(row["kind"], row["lang"], msgs, tuple(row["source_ref"]),
                       MappingProxyType(dict(row["quality"])), str(row["conversation"]))  # fmt: skip
    except (KeyError, TypeError, ValueError):
        raise UkiError(ErrorCode.E_DATASET_INVALID) from None


def pii_gate(texts: Iterable[str]) -> None:
    """Last check before training: any detectable PII left in the scrubbed dataset stops the night."""
    hits = sum(1 for t in texts if detect_spans(t))
    if hits:
        raise UkiError(ErrorCode.E_PII_GATE_FAILED, {"strings_with_pii": hits})


def ledger_key(record_id: str, salt: bytes) -> str:
    return hmac.new(salt, record_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def read_ledger(path: Path) -> frozenset[str]:
    if not path.exists():
        return frozenset()
    data = read_json(path, MAX_LEDGER_BYTES)
    if not isinstance(data, list) or not all(isinstance(k, str) for k in data):
        raise UkiError(ErrorCode.E_DATASET_INVALID)
    return frozenset(data)


def pack(files: Mapping[str, bytes]) -> bytes:
    """Deterministic single blob of a backend snapshot (name and length prefixed), the adapter's weights."""
    out = bytearray()
    for name in sorted(files):
        raw = name.encode("utf-8")
        out += len(raw).to_bytes(4, "big") + raw + len(files[name]).to_bytes(8, "big") + files[name]
    return bytes(out)


def unpack(blob: bytes) -> dict[str, bytes]:
    """Inverse of `pack`; a truncated or malformed blob is E_CHECKPOINT_CORRUPT."""
    out: dict[str, bytes] = {}
    pos = 0
    try:
        while pos < len(blob):
            n = int.from_bytes(blob[pos : pos + 4], "big")
            if pos + 4 + n + 8 > len(blob):
                raise ValueError("truncated header")
            name = blob[pos + 4 : pos + 4 + n].decode("utf-8")
            pos += 4 + n
            size = int.from_bytes(blob[pos : pos + 8], "big")
            data = blob[pos + 8 : pos + 8 + size]
            if len(data) != size or not name or name in out:
                raise ValueError("truncated or duplicate entry")
            out[name] = data
            pos += 8 + size
    except (UnicodeDecodeError, ValueError):
        raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT) from None
    return out
