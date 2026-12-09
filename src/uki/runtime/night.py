"""Night state machine (8.8): PRECHECK → … → CLEANUP, persisted after every phase in night_state.json.

Any phase may be killed or aborted; the next window resumes at the first incomplete phase (PRECHECK always
re-runs: conditions change between windows). TRAIN may need several windows (`done=False`). The train deadline is
derived from the window minus guard/finalize/reserve, so a slow prep cuts training, never the Guard.
Only closed abort codes and numeric counters are persisted (I-2): exceptions never carry text into state.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from uki.core.errors import NIGHT_ABORT_REASONS, ErrorCode, UkiError

PHASES = ("PRECHECK", "INGEST_DELTA", "SCRUB", "DATASET_DELTA", "PLAN", "TRAIN", "GUARD", "DECIDE", "REPORT",
          "CLEANUP")  # fmt: skip
ALWAYS_RERUN = frozenset({"PRECHECK"})
MODES = frozenset({"train_local", "companion", "rag_skills_only"})


@dataclass(frozen=True)
class NightBudget:
    window_min: int = 360
    prep_min: int = 30
    train_min: int = 270
    guard_min: int = 30
    finalize_min: int = 10
    reserve_min: int = 20

    def __post_init__(self) -> None:
        parts = self.prep_min + self.train_min + self.guard_min + self.finalize_min + self.reserve_min
        if parts > self.window_min or min(self.prep_min, self.train_min, self.guard_min) < 0:
            raise ValueError("night budget does not fit the window")


@dataclass(frozen=True)
class PhaseOutcome:
    done: bool
    counts: Mapping[str, int | float] = field(default_factory=lambda: MappingProxyType({}))
    mode: str | None = None

    def __post_init__(self) -> None:
        if any(isinstance(v, bool) or not isinstance(v, int | float) for v in self.counts.values()):
            raise TypeError("counts must be numeric")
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
            if st.get("night_id") == night_id:
                return dict(st)
        except (OSError, ValueError):
            pass
        return _fresh(night_id, self.clock())

    def _save(self, st: Mapping[str, Any]) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def _deadline(self, started: float) -> float:
        b = self.budget
        return started + (b.window_min - b.guard_min - b.finalize_min - b.reserve_min) * 60

    def _run_phase(self, name: str, st: dict[str, Any]) -> tuple[PhaseOutcome | None, str | None]:
        ctx = NightContext(st["night_id"], st["started_s"], self._deadline(st["started_s"]),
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
        st["abort_reason"] = None
        for name in PHASES:
            if name in st["completed"] and name not in ALWAYS_RERUN:
                continue
            t0 = self.clock()
            out, abort = self._run_phase(name, st)
            st["phases_min"][name] = round(st["phases_min"].get(name, 0.0) + (self.clock() - t0) / 60, 3)
            if out is not None:
                for k, v in out.counts.items():
                    st["counts"][k] = st["counts"].get(k, 0) + v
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
