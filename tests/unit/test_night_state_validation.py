"""night_state.json is persisted across reboots and read back: NaN / non-finite numbers and forged `mode` values must
not survive a reload or reach the night report (schemas/night_report.v1.json)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from uki.runtime.night import PHASES, NightBudget, NightRunner, PhaseOutcome


def _runner(path: Path, clock=lambda: 1000.0) -> NightRunner:
    phases = {p: (lambda ctx: PhaseOutcome(done=True, counts={"n": 1})) for p in PHASES}
    return NightRunner(path, phases, NightBudget(), clock)


def _state(**kw: object) -> dict[str, object]:
    st: dict[str, object] = {"night_id": "n1", "started_s": 1000.0, "completed": list(PHASES[:2]),
                             "counts": {"n": 2}, "phases_min": {"PRECHECK": 0.1}, "abort_reason": None, "mode": None}  # fmt: skip
    st.update(kw)
    return st


@pytest.mark.parametrize(
    "tamper",
    [
        {"started_s": math.nan},
        {"started_s": math.inf},
        {"started_s": True},
        {"counts": {"n": math.nan}},
        {"counts": {"n": math.inf}},
        {"phases_min": {"PRECHECK": math.nan}},
        {"mode": "rm -rf /"},
        {"mode": 7},
    ],
)
def test_tampered_state_is_discarded_and_the_night_restarts(tmp_path: Path, tamper: dict[str, object]) -> None:
    path = tmp_path / "night_state.json"
    path.write_text(json.dumps(_state(**tamper)))  # json.dumps emits NaN / Infinity literals Python reads back
    report = _runner(path).run("n1")
    assert report["completed"] == list(PHASES), "a forged state must restart the night, not resume it"
    assert report["counts"] == {"n": len(PHASES)}  # a fresh night: PRECHECK reports 1, each later phase adds 1
    assert report["mode"] is None
    json.dumps(report, allow_nan=False)  # the report must be strict JSON


def test_valid_state_is_resumed(tmp_path: Path) -> None:
    path = tmp_path / "night_state.json"
    path.write_text(json.dumps(_state(mode="train_local")))
    report = _runner(path).run("n1")
    assert report["completed"] == list(PHASES)
    assert report["counts"]["n"] == 1 + (len(PHASES) - 2)  # PRECHECK re-reports; INGEST_DELTA is not re-run
    assert report["mode"] == "train_local"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_phase_outcome_rejects_non_finite_counts(bad: float) -> None:
    with pytest.raises(TypeError):
        PhaseOutcome(done=True, counts={"n": bad})
