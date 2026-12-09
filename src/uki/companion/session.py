"""Companion job session on the laptop (5.7): PAIR → OFFER → UPLOAD → TRAIN → RETURN → WIPE, strictly in order.

Accepts only a PII-scrubbed TrainSet (schema-valid, pii_clean=true, AND re-scanned here: defence in depth).
Every failure after data arrived wipes the job directory. Errors carry closed codes and counts only (I-2).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import shutil
import tempfile
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, NoReturn

from uki.companion.netguard import is_lan_address
from uki.companion.pairing import PairingPolicy, PairingState, new_code
from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.pii.detect import detect_spans


class SessionState(Enum):
    NEW = "new"
    PAIRED = "paired"
    OFFERED = "offered"
    UPLOADED = "uploaded"
    TRAINING = "training"
    RETURNED = "returned"
    WIPED = "wiped"
    ABORTED = "aborted"


@dataclass(frozen=True)
class Limits:
    max_upload_bytes: int = 64 * 2**20
    max_examples: int = 50_000
    max_adapter_bytes: int = 512 * 2**20
    max_steps: int = 100_000
    seq_range: tuple[int, int] = (64, 4096)
    state_timeout_s: float = 600.0  # between protocol messages; training progress is reported by the shell
    max_requests_per_min: int = 60


_OFFER_KEYS = {"base_id", "steps", "seq"}


class CompanionSession:
    def __init__(self, root: Path, base_id: str, clock: Callable[[], float], limits: Limits,
                 policy: PairingPolicy | None = None) -> None:  # fmt: skip
        self.root, self.base_id, self.clock, self.limits = root, base_id, clock, limits
        root.mkdir(parents=True, exist_ok=True)
        self.code = new_code()  # shown on the laptop screen only
        self._pairing = PairingState.issue(self.code, policy or PairingPolicy(), clock)
        self.state = SessionState.NEW
        self.workdir: Path | None = None
        self._last = clock()
        self._requests: deque[float] = deque()

    # --- helpers -----------------------------------------------------------------------------------------------------
    def _fail(self, code: ErrorCode, counts: Mapping[str, int] | None = None) -> NoReturn:
        had_data = self.workdir is not None
        self._remove_workdir()
        self.state = SessionState.WIPED if had_data else SessionState.ABORTED
        raise UkiError(code, counts)

    def _expect(self, state: SessionState) -> None:
        if self.clock() - self._last > self.limits.state_timeout_s:
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        if self.state is not state:
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        self.tick()

    def _advance(self, state: SessionState) -> None:
        self.state, self._last = state, self.clock()

    def tick(self) -> None:
        now = self.clock()
        while self._requests and now - self._requests[0] >= 60:
            self._requests.popleft()
        if len(self._requests) >= self.limits.max_requests_per_min:
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        self._requests.append(now)

    def _remove_workdir(self) -> None:
        if self.workdir is not None:
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None

    # --- protocol ----------------------------------------------------------------------------------------------------
    def pair(self, peer_ip: str, pake_ok: bool) -> None:
        if self.state is not SessionState.NEW or not is_lan_address(peer_ip):
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        try:
            self._pairing, ok = self._pairing.attempt(pake_ok)
        except UkiError:
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        if not ok:
            raise UkiError(ErrorCode.E_COMPANION_UNREACHABLE, {"attempts": self._pairing.attempts})
        self._advance(SessionState.PAIRED)

    def offer(self, plan: Mapping[str, Any]) -> None:
        self._expect(SessionState.PAIRED)
        lo, hi = self.limits.seq_range
        ok = (set(plan) == _OFFER_KEYS and plan["base_id"] == self.base_id
              and all(type(plan[k]) is int for k in ("steps", "seq"))
              and 0 < plan["steps"] <= self.limits.max_steps and lo <= plan["seq"] <= hi)  # fmt: skip
        if not ok:
            self._fail(ErrorCode.E_DATASET_INVALID)
        self._advance(SessionState.OFFERED)

    def _parse(self, blob: bytes) -> list[dict[str, Any]]:
        try:
            lines = [ln for ln in blob.decode("utf-8").splitlines() if ln.strip()]
        except UnicodeDecodeError:
            self._fail(ErrorCode.E_DATASET_INVALID)
        if not lines or len(lines) > self.limits.max_examples:
            self._fail(ErrorCode.E_DATASET_INVALID, {"examples": len(lines)})
        out = []
        for ln in lines:
            try:
                obj = json.loads(ln)
            except ValueError:
                self._fail(ErrorCode.E_DATASET_INVALID)
            if not is_valid("training_example.v1", obj):
                self._fail(ErrorCode.E_DATASET_INVALID)
            out.append(obj)
        return out

    def upload(self, blob: bytes, sha256_hex: str) -> None:
        self._expect(SessionState.OFFERED)
        if len(blob) > self.limits.max_upload_bytes:
            self._fail(ErrorCode.E_DATASET_INVALID, {"bytes": len(blob)})
        if not hmac.compare_digest(hashlib.sha256(blob).hexdigest(), sha256_hex):
            self._fail(ErrorCode.E_DATASET_INVALID)
        examples = self._parse(blob)
        hits = sum(1 for e in examples for m in e["messages"] if detect_spans(m["content"]))
        if hits:
            self._fail(ErrorCode.E_PII_GATE_FAILED, {"messages_with_pii": hits})
        self.workdir = Path(tempfile.mkdtemp(prefix="job-", dir=self.root))  # 0o700
        (self.workdir / "trainset.jsonl").write_bytes(blob)
        self._advance(SessionState.UPLOADED)

    def start_training(self) -> None:
        self._expect(SessionState.UPLOADED)
        self._advance(SessionState.TRAINING)

    def return_adapter(self, adapter: bytes) -> bytes:
        self._expect(SessionState.TRAINING)
        if len(adapter) > self.limits.max_adapter_bytes:
            self._fail(ErrorCode.E_BACKEND_ERROR, {"bytes": len(adapter)})
        self._advance(SessionState.RETURNED)
        return adapter

    def wipe(self) -> None:
        self._remove_workdir()
        self.state = SessionState.WIPED
