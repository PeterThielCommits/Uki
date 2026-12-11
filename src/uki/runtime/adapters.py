"""Adapter store (5.5, A.4, I-8): signed headers, compatibility check, and an atomic `current` pointer.

An adapter becomes current only through `apply(decision)` with an accepted Guard decision; a rollback leaves the
pointer untouched, so the previous accepted adapter stays in service (instant rollback = no-op on the pointer).
HMAC over (canonical header, sha256(weights)) with a device key (Keychain/Keystore in the app) detects tampering.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from uki.core.errors import ErrorCode, UkiError
from uki.core.fsutil import atomic_write, read_capped
from uki.eval.guard import Decision

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")  # fullmatch: no trailing newline
_STRICT = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True)
class BaseSpec:
    model_id: str
    revision_sha: str
    tokenizer_hash: str
    quant: str


class _Base(BaseModel):
    model_config = _STRICT
    model_id: str
    revision_sha: str
    tokenizer_hash: str
    quant: str


class _Lora(BaseModel):
    model_config = _STRICT
    rank: int = Field(ge=1)
    alpha: float = Field(gt=0)
    targets: tuple[str, ...] = Field(min_length=1)


class _Train(BaseModel):
    model_config = _STRICT
    night_index: int = Field(ge=0)
    parent_adapter_id: str | None
    dataset_manifest_hash: str
    config_hash: str
    tokens_seen: int = Field(ge=0)
    seed: int
    backend: str


class AdapterHeader(BaseModel):
    model_config = _STRICT
    format_version: Literal[1] = 1
    adapter_id: str
    kind: Literal["personal", "skills"] = "personal"
    base: _Base
    lora: _Lora
    train: _Train
    created_at: str


def make_header(adapter_id: str, base: BaseSpec, *, rank: int, alpha: float, targets: tuple[str, ...],
                night_index: int, parent: str | None, dataset_hash: str, config_hash: str, tokens_seen: int,
                seed: int, backend: str) -> AdapterHeader:  # fmt: skip
    return AdapterHeader(
        adapter_id=adapter_id, base=_Base(**base.__dict__), lora=_Lora(rank=rank, alpha=alpha, targets=targets),
        train=_Train(night_index=night_index, parent_adapter_id=parent, dataset_manifest_hash=dataset_hash,
                     config_hash=config_hash, tokens_seen=tokens_seen, seed=seed, backend=backend),
        created_at=_dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )  # fmt: skip


@dataclass(frozen=True)
class LoraSpec:
    rank: int
    alpha: float
    targets: tuple[str, ...]


_MAC_ADAPTER, _MAC_POINTER = b"uki-adapter-v1\x00", b"uki-ptr-v1\x00"
MAX_ADAPTER_BYTES = 1 << 30
_MAX_META = 1 << 16


class AdapterStore:
    def __init__(self, root: Path, key: bytes, runtime_base: BaseSpec, runtime_lora: LoraSpec | None = None,
                 keep_accepted: int = 3) -> None:  # fmt: skip
        if len(key) < 32:
            raise ValueError("HMAC key must be >= 32 bytes")
        if keep_accepted < 1:
            raise ValueError("keep_accepted >= 1")
        self.root, self._key, self.base, self.lora, self.keep = root, key, runtime_base, runtime_lora, keep_accepted
        root.mkdir(parents=True, exist_ok=True)

    def _mac(self, domain: bytes, *parts: bytes) -> str:
        return hmac.new(self._key, domain + b"\x00".join(parts), hashlib.sha256).hexdigest()

    def _adapter_mac(self, header_json: bytes, weights: bytes) -> str:
        return self._mac(_MAC_ADAPTER, header_json, hashlib.sha256(weights).digest())

    def put(self, header: AdapterHeader, weights: bytes) -> Path:
        if not _ID.fullmatch(header.adapter_id):
            raise ValueError("unsafe adapter id")
        d = self.root / header.adapter_id
        if d.exists():
            raise ValueError("adapter id already exists (adapters are immutable)")
        hj = json.dumps(header.model_dump(mode="json"), sort_keys=True).encode()
        tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=self.root))
        try:
            for name, data in (("header.json", hj), ("weights.bin", weights),
                               ("hmac", self._adapter_mac(hj, weights).encode())):  # fmt: skip
                atomic_write(tmp / name, data)
            os.rename(tmp, d)  # fails if d appeared meanwhile: never replaces an existing adapter
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)  # `.tmp-*` is invisible to the pruner: it would leak forever
            raise
        _fsync_dir(self.root)
        return d

    def load(self, adapter_id: str) -> tuple[AdapterHeader, bytes]:
        if not _ID.fullmatch(adapter_id):
            raise ValueError("unsafe adapter id")
        d = self.root / adapter_id
        try:
            hj, mac = read_capped(d / "header.json", _MAX_META), read_capped(d / "hmac", _MAX_META)
            weights = read_capped(d / "weights.bin", MAX_ADAPTER_BYTES)
            if not hmac.compare_digest(mac, self._adapter_mac(hj, weights).encode()):
                raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT)
            header = AdapterHeader.model_validate_json(hj)
        except (OSError, ValidationError):
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT) from None
        if header.adapter_id != adapter_id:  # a validly signed adapter copied under another name
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT)
        if _Base(**self.base.__dict__) != header.base or (
            self.lora is not None and (header.lora.rank, header.lora.alpha, header.lora.targets)
            != (self.lora.rank, self.lora.alpha, self.lora.targets)
        ):
            raise UkiError(ErrorCode.E_ADAPTER_INCOMPATIBLE)
        return header, weights

    # --- signed pointer: history of accepted adapters, each with its own Guard scale ----------------------------------
    def _history(self) -> list[tuple[str, float]]:
        p = self.root / "current.json"
        if not p.exists():
            return []
        try:
            doc = json.loads(read_capped(p, _MAX_META))
            body = doc["body"]  # MAC is over the stored body string: no re-serialisation (portable to Swift/Kotlin)
            if not isinstance(body, str) or not hmac.compare_digest(str(doc["mac"]), self._mac(_MAC_POINTER, body.encode())):
                return []
            out = [(str(e["id"]), float(e["scale"])) for e in json.loads(body)]
        except (UkiError, ValueError, KeyError, TypeError, RecursionError):
            return []  # tampered / corrupt pointer => fail safe: base model only, never an unvetted adapter
        ok = all(_ID.fullmatch(i) and math.isfinite(sc) and 0 < sc <= 1 for i, sc in out)
        return out if ok else []

    def _write_history(self, hist: list[tuple[str, float]]) -> None:
        body = json.dumps([{"id": i, "scale": sc} for i, sc in hist], sort_keys=True, separators=(",", ":"))
        atomic_write(self.root / "current.json",
                     json.dumps({"body": body, "mac": self._mac(_MAC_POINTER, body.encode())}).encode())  # fmt: skip

    def accepted_history(self) -> tuple[str, ...]:
        return tuple(i for i, _ in self._history())

    def current(self) -> str | None:
        h = self._history()
        return h[-1][0] if h else None

    def apply(self, decision: Decision, candidate_id: str, *, keep_pending: Iterable[str] = ()) -> str | None:
        """Promote the candidate iff Guard accepted it; return the adapter id in service afterwards. Idempotent.
        Allow-list: only a consistent "accepted" / "accepted_scaled" promotes; anything else is refused loudly.
        Promoting prunes every adapter outside the history (rejected or orphaned candidates of earlier nights):
        a candidate that is trained but not judged yet must be named in `keep_pending`, or it is deleted."""
        pending = tuple(keep_pending)
        if not all(_ID.fullmatch(i) for i in pending):
            raise ValueError("unsafe adapter id")
        if decision.decision == "rolled_back" or candidate_id == self.current():
            return self.current()
        scale = _promotion_scale(decision)
        self.load(candidate_id)  # never point at an adapter that does not verify
        rest = [(i, sc) for i, sc in self._history() if i != candidate_id]  # re-accepting moves it, never duplicates
        hist = [*rest, (candidate_id, scale)][-self.keep :]
        self._write_history(hist)
        self._prune({i for i, _ in hist} | set(pending))
        return candidate_id

    def undo(self) -> str | None:
        """The user's "undo last night": drop the newest accepted adapter from service and return the one now in
        service (None = base model). Its files stay until the next promotion prunes them, so an undo by mistake is
        recoverable by re-accepting the same id. Undo on an empty history is a no-op."""
        hist = self._history()
        if hist:
            self._write_history(hist[:-1])
        return self.current()

    def _prune(self, keep: set[str]) -> None:
        for d in self.root.iterdir():
            if not d.is_dir() or d.is_symlink():
                continue
            # `.tmp-*` here is a crashed put (one writer per device, and `apply` runs after `put` returned)
            if d.name.startswith(".tmp-") or (not d.name.startswith(".") and d.name not in keep):
                shutil.rmtree(d, ignore_errors=True)

    def load_current(self) -> tuple[AdapterHeader, bytes, float] | None:
        """Newest accepted adapter that still verifies, with the scale Guard accepted IT at."""
        for aid, scale in reversed(self._history()):
            try:
                header, weights = self.load(aid)
            except UkiError:
                continue
            return header, weights, scale
        return None


def _promotion_scale(d: Decision) -> float:
    scale = d.scale
    ok = d.reason is None and (
        (d.decision == "accepted" and scale is None)
        or (d.decision in ("accepted", "accepted_scaled") and isinstance(scale, float | int) and not isinstance(scale, bool)
            and math.isfinite(scale) and 0 < scale <= 1)
    )  # fmt: skip
    if not ok:
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1})
    return 1.0 if scale is None else float(scale)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
