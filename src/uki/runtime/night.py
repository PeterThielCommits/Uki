"""Night state machine (8.8): PRECHECK → … → CLEANUP, persisted after every phase in night_state.json.

Any phase may be killed or aborted; the next window resumes at the first incomplete phase (PRECHECK always
re-runs: conditions change between windows). TRAIN may need several windows (`done=False`). The train deadline is
derived from the window minus guard/finalize/reserve, so a slow prep cuts training, never the Guard.
Only closed abort codes and numeric counters are persisted (I-2): exceptions never carry text into state.
The clock must be wall time (epoch seconds): `started_s` is persisted across reboots. A malformed or
tampered state file (e.g. GUARD marked done out of order, a missing or extra key) is discarded and the night
restarts. A night whose phases are all complete is final: running it again changes nothing.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from uki.core.errors import NIGHT_ABORT_REASONS, ErrorCode, UkiError
from uki.core.fsutil import atomic_write

PHASES = ("PRECHECK", "INGEST_DELTA", "SCRUB", "DATASET_DELTA", "PLAN", "TRAIN", "GUARD", "DECIDE", "REPORT",
          "CLEANUP")  # fmt: skip
ALWAYS_RERUN = frozenset({"PRECHECK"})
_COUNT_KEY = re.compile(r"[a-z0-9_]{1,48}")  # fullmatch; same as schemas/night_report.v1.json
MODES = frozenset({"train_local", "companion", "rag_skills_only"})
_STATE_KEYS = frozenset({"night_id", "started_s", "completed", "counts", "phases_min", "abort_reason", "mode"})
_OPTIONAL_KEYS = frozenset({"window_s"})  # start of the current window; absent in states written before it existed
_ABORT_VALUES = frozenset(c.value for c in NIGHT_ABORT_REASONS)


@dataclass(frozen=True)
class NightBudget:
    window_min: int = 360
    prep_min: int = 30
    train_min: int = 270
    guard_min: int = 30
    finalize_min: int = 10
    reserve_min: int = 20

    def __post_init__(self) -> None:
        fields = (self.window_min, self.prep_min, self.train_min, self.guard_min, self.finalize_min, self.reserve_min)
        if not all(math.isfinite(v) and v >= 0 for v in fields):
            raise ValueError("night budget minutes must be finite and >= 0")
        if sum(fields[1:]) > self.window_min:
            raise ValueError("night budget does not fit the window")


@dataclass(frozen=True)
class PhaseOutcome:
    done: bool
    counts: Mapping[str, int | float] = field(default_factory=lambda: MappingProxyType({}))
    mode: str | None = None

    def __post_init__(self) -> None:
        if any(
            isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in self.counts.values()
        ):
            raise TypeError("counts must be finite numbers")
        if not all(isinstance(k, str) and _COUNT_KEY.fullmatch(k) for k in self.counts):
            raise TypeError("count keys must match the report schema pattern")
        if self.mode is not None and self.mode not in MODES:
            raise ValueError("unknown mode")


@dataclass(frozen=True)
class NightContext:
    night_id: str
    started_s: float
    train_deadline_s: float
    counts: Mapping[str, int | float]


Phase = Callable[[NightContext], PhaseOutcome]


def _fresh(night_id: str, now: float) -> dict[str, Any]:
    return {"night_id": night_id, "started_s": now, "completed": [], "counts": {}, "phases_min": {},
            "abort_reason": None, "mode": None}  # fmt: skip


def _well_formed(st: Mapping[str, Any]) -> bool:
    """Exactly the keys `_fresh` writes; completed an in-order prefix of PHASES (no skipping GUARD); counters and
    time finite numbers under schema-safe keys; mode and abort_reason from their closed sets (copied into the report)."""
    if not _STATE_KEYS <= set(st) <= _STATE_KEYS | _OPTIONAL_KEYS:
        return False
    done = st.get("completed")
    counts, mins, started = st.get("counts"), st.get("phases_min"), st.get("started_s")
    if not isinstance(done, list) or done != list(PHASES[: len(done)]):
        return False
    if not isinstance(counts, dict) or not isinstance(mins, dict):
        return False
    if st.get("mode") is not None and st.get("mode") not in MODES:
        return False
    if st.get("abort_reason") is not None and st.get("abort_reason") not in _ABORT_VALUES:
        return False
    if not all(isinstance(k, str) and _COUNT_KEY.fullmatch(k) for k in counts) or not set(mins) <= set(PHASES):
        return False
    nums = [started, st.get("window_s", started), *counts.values(), *mins.values()]  # json.loads accepts NaN / Infinity: reject them here
    return all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in nums)


class NightRunner:
    def __init__(self, state_path: Path, phases: Mapping[str, Phase], budget: NightBudget,
                 clock: Callable[[], float]) -> None:  # fmt: skip
        missing = set(PHASES) - set(phases)
        if missing:
            raise ValueError(f"missing phases: {sorted(missing)}")
        self.path, self.phases, self.budget, self.clock = state_path, phases, budget, clock

    def _load(self, night_id: str) -> dict[str, Any]:
        try:
            st = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(st, dict) and st.get("night_id") == night_id and _well_formed(st):
                return st
        except (OSError, ValueError, RecursionError):
            pass
        return _fresh(night_id, self.clock())  # unknown / tampered / other night => start this night fresh

    def _save(self, st: Mapping[str, Any]) -> None:
        atomic_write(self.path, json.dumps(st, sort_keys=True).encode("utf-8"))

    def _deadline(self, started: float) -> float:
        b = self.budget
        return started + (b.window_min - b.guard_min - b.finalize_min - b.reserve_min) * 60

    def _run_phase(self, name: str, st: dict[str, Any]) -> tuple[PhaseOutcome | None, str | None]:
        ctx = NightContext(st["night_id"], st["started_s"], self._deadline(st.get("window_s", st["started_s"])),
                           MappingProxyType(dict(st["counts"])))  # fmt: skip
        try:
            return self.phases[name](ctx), None
        except UkiError as e:
            code = e.code if e.code in NIGHT_ABORT_REASONS else ErrorCode.E_BACKEND_ERROR
            return None, code.value
        except Exception:  # noqa: BLE001 - any crash is a closed code; message (may hold user text) is dropped
            return None, ErrorCode.E_BACKEND_ERROR.value

    def run(self, night_id: str) -> dict[str, Any]:
        st = self._load(night_id)
        if st["completed"] == list(PHASES):
            return self.report(st)  # a finished night is final: no re-run, no new abort reason
        st["abort_reason"] = None
        now, window = self.clock(), st.get("window_s", st["started_s"])
        if now - window >= self.budget.window_min * 60:  # a later window: TRAIN gets this window's time, not a past one
            window = now
        st["window_s"] = window
        for name in PHASES:
            if name in st["completed"] and name not in ALWAYS_RERUN:
                continue
            t0 = self.clock()
            out, abort = self._run_phase(name, st)
            st["phases_min"][name] = round(st["phases_min"].get(name, 0.0) + (self.clock() - t0) / 60, 3)
            if out is not None:
                for k, v in out.counts.items():  # re-run phases (PRECHECK) report a fresh value, not a sum
                    st["counts"][k] = v if name in ALWAYS_RERUN else st["counts"].get(k, 0) + v
                st["mode"] = out.mode or st["mode"]
                if not out.done:
                    abort = ErrorCode.E_WINDOW_EXHAUSTED.value
            if abort is not None:
                st["abort_reason"] = abort
                self._save(st)
                return self.report(st)
            if name not in st["completed"]:
                st["completed"].append(name)
            self._save(st)
        return self.report(st)

    @staticmethod
    def report(st: Mapping[str, Any]) -> dict[str, Any]:
        keys = ("night_id", "abort_reason", "phases_min", "counts", "completed", "mode")
        return {k: json.loads(json.dumps(st[k])) for k in keys}
