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
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from uki.core.errors import ErrorCode, UkiError
from uki.eval.guard import Decision

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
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


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class AdapterStore:
    def __init__(self, root: Path, key: bytes, runtime_base: BaseSpec, keep_accepted: int = 3) -> None:
        if len(key) < 32:
            raise ValueError("HMAC key must be >= 32 bytes")
        if keep_accepted < 1:
            raise ValueError("keep_accepted >= 1")
        self.root, self._key, self.base, self.keep = root, key, runtime_base, keep_accepted
        root.mkdir(parents=True, exist_ok=True)

    def _mac(self, header_json: bytes, weights: bytes) -> str:
        msg = header_json + b"\x00" + hashlib.sha256(weights).digest()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def put(self, header: AdapterHeader, weights: bytes) -> Path:
        if not _ID.match(header.adapter_id):
            raise ValueError("unsafe adapter id")
        hj = json.dumps(header.model_dump(mode="json"), sort_keys=True).encode()
        d = self.root / header.adapter_id
        tmp = self.root / f".tmp-{header.adapter_id}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        for name, data in (("header.json", hj), ("weights.bin", weights), ("hmac", self._mac(hj, weights).encode())):
            _atomic_write(tmp / name, data)
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)
        return d

    def load(self, adapter_id: str) -> tuple[AdapterHeader, bytes]:
        if not _ID.match(adapter_id):
            raise ValueError("unsafe adapter id")
        d = self.root / adapter_id
        try:
            hj, weights, mac = ((d / n).read_bytes() for n in ("header.json", "weights.bin", "hmac"))
            if not hmac.compare_digest(mac.decode(), self._mac(hj, weights)):
                raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT)
            header = AdapterHeader.model_validate_json(hj)
        except (OSError, UnicodeDecodeError, ValidationError):
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT) from None
        if _Base(**self.base.__dict__) != header.base:
            raise UkiError(ErrorCode.E_ADAPTER_INCOMPATIBLE)
        return header, weights

    # --- pointer / history -----------------------------------------------------------------------------------------
    def _pointer(self) -> dict[str, object]:
        p = self.root / "current.json"
        if not p.exists():
            return {"history": [], "scale": None}
        return dict(json.loads(p.read_text()))

    def accepted_history(self) -> tuple[str, ...]:
        return tuple(str(x) for x in self._pointer()["history"])  # type: ignore[attr-defined]

    def current(self) -> str | None:
        h = self.accepted_history()
        return h[-1] if h else None

    def current_scale(self) -> float | None:
        s = self._pointer()["scale"]
        return float(s) if isinstance(s, int | float) else None

    def apply(self, decision: Decision, candidate_id: str) -> str | None:
        """Promote the candidate iff Guard accepted it; return the adapter id in service afterwards."""
        if decision.decision == "rolled_back":
            return self.current()
        self.load(candidate_id)  # never point at an adapter that does not verify
        history = [*self.accepted_history(), candidate_id][-self.keep :]
        _atomic_write(self.root / "current.json", json.dumps({"history": history, "scale": decision.scale}).encode())
        self._prune(set(history) | {candidate_id})
        return candidate_id

    def _prune(self, keep: set[str]) -> None:
        for d in self.root.iterdir():
            if d.is_dir() and not d.name.startswith(".") and d.name not in keep:
                shutil.rmtree(d, ignore_errors=True)

    def load_current(self) -> tuple[AdapterHeader, bytes] | None:
        """Newest accepted adapter that still verifies (bit rot / tamper => previous accepted)."""
        for aid in reversed(self.accepted_history()):
            try:
                return self.load(aid)
            except UkiError:
                continue
        return None
