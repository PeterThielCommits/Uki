"""Companion job session on the laptop (5.7): PAIR → OFFER → UPLOAD → TRAIN → RETURN(+WIPE), strictly in order.

Accepts only a PII-scrubbed TrainSet: schema-valid, pii_clean=true, no duplicate JSON keys, and EVERY string field
re-scanned here (defence in depth). Only the canonical re-serialisation of validated objects reaches disk, never the
raw upload. Every failure (any exception) after pairing aborts; once data arrived the job directory is wiped.
Each call after pairing must come from the paired peer. Errors carry closed codes and counts only (I-2).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import shutil
import tempfile
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, NoReturn

from uki.companion.netguard import is_lan_address
from uki.companion.pairing import AttemptLedger, PairingPolicy, PairingState, new_code
from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.pii.detect import detect_spans


class SessionState(Enum):
    NEW = "new"
    PAIRED = "paired"
    OFFERED = "offered"
    UPLOADED = "uploaded"
    TRAINING = "training"
    WIPED = "wiped"
    ABORTED = "aborted"


@dataclass(frozen=True)
class Limits:
    max_upload_bytes: int = 64 * 2**20
    max_line_bytes: int = 256 * 2**10
    max_examples: int = 50_000
    max_adapter_bytes: int = 512 * 2**20
    max_steps: int = 100_000
    seq_range: tuple[int, int] = (64, 4096)
    state_timeout_s: float = 600.0  # between messages; the shell reports training progress via `progress()`
    max_requests_per_min: int = 60

    def __post_init__(self) -> None:
        nums = (self.max_upload_bytes, self.max_line_bytes, self.max_examples, self.max_adapter_bytes,
                self.max_steps, self.state_timeout_s, self.max_requests_per_min)  # fmt: skip
        lo, hi = self.seq_range
        if not all(math.isfinite(v) and v > 0 for v in (*nums, lo, hi)) or not lo <= hi:  # NaN would disable a cap
            raise ValueError("invalid companion limits")


_OFFER_KEYS = {"base_id", "steps", "seq"}


def _no_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def sweep_stale_jobs(root: Path) -> int:
    """Delete job directories left by a crashed/killed companion process. Call at startup."""
    stale = [p for p in root.glob("job-*") if p.is_dir() and not p.is_symlink()]
    for p in stale:
        shutil.rmtree(p, ignore_errors=True)
    return len(stale)


class CompanionSession:
    def __init__(self, root: Path, base_id: str, clock: Callable[[], float], limits: Limits,
                 policy: PairingPolicy | None = None, ledger: AttemptLedger | None = None) -> None:  # fmt: skip
        self.root, self.base_id, self.clock, self.limits = root, base_id, clock, limits
        root.mkdir(parents=True, exist_ok=True)
        self.code = new_code()  # shown on the laptop screen only
        self._pairing = PairingState.issue(self.code, policy or PairingPolicy(), clock)
        self._ledger = ledger or AttemptLedger(clock)
        self.state = SessionState.NEW
        self.workdir: Path | None = None
        self.peer: str | None = None
        self._last = clock()
        self._requests: deque[float] = deque()

    # --- helpers -----------------------------------------------------------------------------------------------------
    def _fail(self, code: ErrorCode, counts: Mapping[str, int] | None = None) -> NoReturn:
        self._abort_quietly()
        raise UkiError(code, counts)

    def _guarded(self, fn: Callable[[], Any], code: ErrorCode) -> Any:
        try:
            return fn()
        except UkiError as e:
            if self.state not in (SessionState.ABORTED, SessionState.WIPED):
                self._fail(e.code)
            raise
        except (KeyboardInterrupt, SystemExit):
            self._abort_quietly()  # wipe, but never turn an operator interrupt into a protocol error
            raise
        except BaseException:  # noqa: BLE001 - any crash (RecursionError, OSError, …) aborts and wipes; text dropped
            self._fail(code)

    def _abort_quietly(self) -> None:
        had_data = self.workdir is not None
        self._remove_workdir()
        self.state = SessionState.WIPED if had_data else SessionState.ABORTED

    def _expect(self, state: SessionState, peer: str) -> None:
        if self.clock() - self._last > self.limits.state_timeout_s or self.state is not state:
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        if peer != self.peer:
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
    def begin_pairing(self, peer_ip: str) -> None:
        """Count the attempt BEFORE the PAKE runs, so a peer that drops mid-PAKE still spends a guess."""
        if self.state is not SessionState.NEW or not is_lan_address(peer_ip):
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        try:
            self._ledger.spend()
            self._pairing = self._pairing.begin_attempt()
        except UkiError:
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        self.peer = peer_ip

    def finish_pairing(self, peer_ip: str, pake_ok: bool) -> None:
        if self.state is not SessionState.NEW or peer_ip != self.peer or not self._pairing.in_flight:
            self._fail(ErrorCode.E_COMPANION_UNREACHABLE)
        self._pairing = self._pairing.finish(pake_ok)
        if not pake_ok:
            self.peer = None
            raise UkiError(ErrorCode.E_COMPANION_UNREACHABLE, {"attempts": self._pairing.attempts})
        self._advance(SessionState.PAIRED)

    def pair(self, peer_ip: str, pake_ok: bool) -> None:
        self.begin_pairing(peer_ip)
        self.finish_pairing(peer_ip, pake_ok)

    def offer(self, plan: Mapping[str, Any], peer: str) -> None:
        self._expect(SessionState.PAIRED, peer)
        self._guarded(lambda: self._offer(plan), ErrorCode.E_DATASET_INVALID)

    def _offer(self, plan: Any) -> None:
        lo, hi = self.limits.seq_range
        ok = (isinstance(plan, Mapping) and set(plan) == _OFFER_KEYS
              and type(plan["base_id"]) is str and plan["base_id"] == self.base_id
              and all(type(plan[k]) is int for k in ("steps", "seq"))
              and 0 < plan["steps"] <= self.limits.max_steps and lo <= plan["seq"] <= hi)  # fmt: skip
        if not ok:
            self._fail(ErrorCode.E_DATASET_INVALID)
        self._advance(SessionState.OFFERED)

    def _lines(self, blob: bytes) -> Iterator[bytes]:
        """Stream non-empty lines without materialising them all; stop at the example / line-length caps."""
        n = start = 0
        while start < len(blob):
            end = blob.find(b"\n", start)
            end = len(blob) if end < 0 else end
            if end - start > self.limits.max_line_bytes:
                self._fail(ErrorCode.E_DATASET_INVALID, {"line_bytes": end - start})
            raw, start = blob[start:end], end + 1
            if raw.strip():
                n += 1
                if n > self.limits.max_examples:
                    self._fail(ErrorCode.E_DATASET_INVALID, {"examples": n})
                yield raw

    def _validated(self, blob: bytes) -> list[dict[str, Any]]:
        out = []
        for raw in self._lines(blob):
            try:
                obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup_keys)
            except ValueError:
                self._fail(ErrorCode.E_DATASET_INVALID)
            if not is_valid("training_example.v1", obj):
                self._fail(ErrorCode.E_DATASET_INVALID)
            out.append(obj)
        if not out:
            self._fail(ErrorCode.E_DATASET_INVALID)
        return out

    def _upload(self, blob: bytes, sha256_hex: str) -> None:
        if len(blob) > self.limits.max_upload_bytes:
            self._fail(ErrorCode.E_DATASET_INVALID, {"bytes": len(blob)})
        if not hmac.compare_digest(hashlib.sha256(blob).hexdigest().encode(), sha256_hex.encode("utf-8", "replace")):
            self._fail(ErrorCode.E_DATASET_INVALID)
        examples = self._validated(blob)
        # the uploaded `id` is replaced (it could smuggle 16 digits); every other string is scanned
        local = [{**e, "id": f"ex_{i:016x}"} for i, e in enumerate(examples)]
        hits = sum(1 for e in local for s in _strings({k: v for k, v in e.items() if k != "id"}) if detect_spans(s))
        if hits:
            self._fail(ErrorCode.E_PII_GATE_FAILED, {"strings_with_pii": hits})
        canonical = "\n".join(json.dumps(e, ensure_ascii=False, sort_keys=True) for e in local).encode()
        self.workdir = Path(tempfile.mkdtemp(prefix="job-", dir=self.root))  # 0o700
        (self.workdir / "trainset.jsonl").write_bytes(canonical)
        self._advance(SessionState.UPLOADED)

    def upload(self, blob: bytes, sha256_hex: str, peer: str) -> None:
        self._expect(SessionState.OFFERED, peer)
        self._guarded(lambda: self._upload(blob, sha256_hex), ErrorCode.E_DATASET_INVALID)

    def start_training(self, peer: str) -> None:
        self._expect(SessionState.UPLOADED, peer)
        self._advance(SessionState.TRAINING)

    def progress(self, peer: str) -> None:
        """Training heartbeat from the shell: keeps a long job alive (refreshes the state timeout)."""
        self._expect(SessionState.TRAINING, peer)
        self._last = self.clock()

    def return_adapter(self, adapter: bytes, peer: str) -> bytes:
        """Hand the adapter back and wipe the job directory in the same step (nothing outlives the job)."""
        self._expect(SessionState.TRAINING, peer)
        return bytes(self._guarded(lambda: self._return(adapter), ErrorCode.E_BACKEND_ERROR))

    def _return(self, adapter: Any) -> bytes:
        if not isinstance(adapter, bytes):
            self._fail(ErrorCode.E_BACKEND_ERROR)
        if len(adapter) > self.limits.max_adapter_bytes:
            self._fail(ErrorCode.E_BACKEND_ERROR, {"bytes": len(adapter)})
        self.wipe()
        return adapter

    def wipe(self) -> None:
        self._remove_workdir()
        self.state = SessionState.WIPED
