"""Review 3: night_state.json needs the exact key set and schema-safe keys; NightBudget fields are all validated; a
finished night is not re-run."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from uki.runtime.night import PHASES, NightBudget, NightRunner, PhaseOutcome


def _runner(path: Path, precheck_abort: bool = False) -> NightRunner:
    def ok(ctx: object) -> PhaseOutcome:
        return PhaseOutcome(done=True, counts={"n": 1})

    def precheck(ctx: object) -> PhaseOutcome:
        if precheck_abort:
            raise RuntimeError("not charging")
        return PhaseOutcome(done=True)

    return NightRunner(path, {**{p: ok for p in PHASES}, "PRECHECK": precheck}, NightBudget(), lambda: 1000.0)


def _state(**kw: object) -> dict[str, object]:
    st: dict[str, object] = {"night_id": "n1", "started_s": 1000.0, "completed": list(PHASES[:2]),
                             "counts": {"n": 2}, "phases_min": {"PRECHECK": 0.1}, "abort_reason": None, "mode": None}  # fmt: skip
    st.update(kw)
    return st


@pytest.mark.parametrize("missing", ["mode", "abort_reason", "counts", "phases_min", "started_s"])
def test_state_missing_a_key_is_discarded_not_a_crash(tmp_path: Path, missing: str) -> None:
    p = tmp_path / "night_state.json"
    st = _state()
    del st[missing]
    p.write_text(json.dumps(st))
    rep = _runner(p).run("n1")
    assert rep["completed"] == list(PHASES)
    assert rep["counts"] == {"n": len(PHASES) - 1}  # fresh night: the stored n=2 was discarded


@pytest.mark.parametrize(
    "tamper",
    [
        {"counts": {"Call Anna +49 151 2345678": 1}},
        {"counts": {"n\n": 1}},
        {"phases_min": {"secret note": 1.0}},
        {"extra_key": 1},
        {"abort_reason": "free text"},
        {"abort_reason": "E_SCHEMA_INVALID"},  # not a night abort reason
    ],
)
def test_tampered_keys_are_discarded(tmp_path: Path, tamper: dict[str, object]) -> None:
    p = tmp_path / "night_state.json"
    p.write_text(json.dumps(_state(**tamper)))
    rep = _runner(p).run("n1")
    assert set(rep["counts"]) == {"n"} and set(rep["phases_min"]) <= set(PHASES)
    assert rep["counts"] == {"n": len(PHASES) - 1}


def test_valid_state_with_abort_reason_resumes(tmp_path: Path) -> None:
    p = tmp_path / "night_state.json"
    p.write_text(json.dumps(_state(abort_reason="E_WINDOW_EXHAUSTED")))
    rep = _runner(p).run("n1")
    assert rep["counts"] == {"n": 2 + len(PHASES) - 2}  # resumed: the stored counter was kept


def test_completed_night_is_a_noop(tmp_path: Path) -> None:
    p = tmp_path / "night_state.json"
    first = _runner(p).run("n1")
    assert first["abort_reason"] is None and first["completed"] == list(PHASES)
    before = p.read_bytes()
    again = _runner(p, precheck_abort=True).run("n1")  # next window, charger unplugged
    assert again == first
    assert p.read_bytes() == before


@pytest.mark.parametrize(
    "kw",
    [{"finalize_min": -100}, {"reserve_min": -1}, {"window_min": -1}, {"prep_min": math.nan},
     {"reserve_min": math.inf}, {"guard_min": -5}],  # fmt: skip
)
def test_night_budget_rejects_negative_or_non_finite(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        NightBudget(**kw)  # type: ignore[arg-type]


def test_train_deadline_never_beyond_window(tmp_path: Path) -> None:
    b = NightBudget()
    r = NightRunner(tmp_path / "s.json", {p: (lambda c: PhaseOutcome(True)) for p in PHASES}, b, lambda: 0.0)
    assert r._deadline(0.0) <= b.window_min * 60
