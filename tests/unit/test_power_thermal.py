"""U2: PowerPolicy (I-4, 8.7) and thermal governor (F.1). Evals C7–C11."""

from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.core.errors import ErrorCode
from uki.runtime.power import PowerPolicy, PowerSnapshot
from uki.runtime.thermal import ANDROID, IOS, GovernorState, observe, pause_after_step

# budget off: the ADR-0014 budget, cautious first run and dip guard have their own tests (test_governor_budget.py)
PLAIN = replace(IOS, max_hot_run_s=None)

OK = PowerSnapshot(charging=True, user_idle=True, battery_pct=55.0, low_power_mode=False, free_storage_gb=10.0,
                   in_window=True)  # fmt: skip
POL = PowerPolicy()


# --- C7 PowerPolicy ------------------------------------------------------------------------------------------------------
def test_all_conditions_met_allows() -> None:
    assert POL.check(OK) is None


@pytest.mark.parametrize(("change", "code"), [
    ({"charging": False}, ErrorCode.E_NOT_CHARGING),
    ({"user_idle": False}, ErrorCode.E_USER_ACTIVE),
    ({"battery_pct": 29.9}, ErrorCode.E_LOW_BATTERY),
    ({"low_power_mode": True}, ErrorCode.E_LOW_BATTERY),
    ({"free_storage_gb": 1.0}, ErrorCode.E_LOW_STORAGE),
    ({"in_window": False}, ErrorCode.E_WINDOW_EXHAUSTED),
    ({"cancelled": True}, ErrorCode.E_CANCELLED_BY_USER),
    ({"os_expiring": True}, ErrorCode.E_OS_EXPIRED),
])  # fmt: skip
def test_each_violation_has_its_code(change: dict, code: ErrorCode) -> None:
    assert POL.check(replace(OK, **change)) is code


def test_battery_threshold_inclusive() -> None:
    assert POL.check(replace(OK, battery_pct=30.0)) is None


def test_user_cancel_wins_over_everything() -> None:
    snap = replace(OK, charging=False, user_idle=False, cancelled=True)
    assert POL.check(snap) is ErrorCode.E_CANCELLED_BY_USER


def test_snapshot_validates_ranges() -> None:
    with pytest.raises(ValueError):
        replace(OK, battery_pct=101.0)
    with pytest.raises(ValueError):
        PowerPolicy(min_battery_pct=-1)


@settings(max_examples=300)
@given(c=st.booleans(), i=st.booleans(), b=st.floats(0, 100), lp=st.booleans(), s=st.floats(0, 100), w=st.booleans())
def test_never_allows_training_off_charger_or_when_user_active(c: bool, i: bool, b: float, lp: bool, s: float,
                                                               w: bool) -> None:  # fmt: skip
    """I-4 as a property: no combination lets a chunk start off-charger or with an active user."""
    snap = PowerSnapshot(charging=c, user_idle=i, battery_pct=b, low_power_mode=lp, free_storage_gb=s, in_window=w)
    if not c or not i:
        assert POL.check(snap) is not None


# --- C8 governor duty + critical pause -------------------------------------------------------------------------------
def test_ios_duty_table() -> None:
    gs = GovernorState.start(PLAIN, "nominal", now=0.0)
    for state, duty in [("nominal", 1.0), ("fair", 0.75), ("serious", 0.30)]:
        gs2, d = observe(PLAIN, GovernorState.start(PLAIN, state, 0.0), state, None, now=1.0)
        assert d.duty == duty
    assert gs.state == "nominal"


def test_critical_saves_and_pauses_until_stably_cool() -> None:
    gs = GovernorState.start(IOS, "nominal", 0.0)
    gs, d = observe(IOS, gs, "critical", None, now=10.0)
    assert d.duty == 0.0 and d.save_checkpoint
    gs, d = observe(IOS, gs, "nominal", None, now=20.0)  # cool but not long enough
    assert d.duty == 0.0
    gs, d = observe(IOS, gs, "nominal", None, now=20.0 + IOS.critical_resume_after_s)
    assert d.duty > 0.0


def test_pause_cool_timer_resets_on_reheat() -> None:
    gs = GovernorState.start(IOS, "critical", 0.0)
    gs, _ = observe(IOS, gs, "nominal", None, 100.0)
    gs, _ = observe(IOS, gs, "fair", None, 400.0)
    gs, d = observe(IOS, gs, "nominal", None, 100.0 + IOS.critical_resume_after_s)
    assert d.duty == 0.0


def test_unknown_state_is_treated_as_hottest() -> None:
    _, d = observe(IOS, GovernorState.start(IOS, "nominal", 0.0), "weird", None, 1.0)
    assert d.duty == 0.0 and d.save_checkpoint


def test_pause_after_step_matches_duty() -> None:
    assert pause_after_step(2.0, 1.0) == 0.0
    assert pause_after_step(2.0, 0.5) == pytest.approx(2.0)
    assert pause_after_step(3.0, 0.75) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        pause_after_step(1.0, 0.0)


# --- C9 hysteresis ----------------------------------------------------------------------------------------------------
def test_cooling_does_not_upshift_before_hold_time() -> None:
    gs = GovernorState.start(PLAIN, "nominal", 0.0)
    gs, d = observe(PLAIN, gs, "serious", None, 10.0)
    assert d.duty == 0.30 and d.save_checkpoint
    gs, d = observe(PLAIN, gs, "nominal", None, 20.0)  # cooling starts at t=20
    assert d.duty == 0.30
    gs, d = observe(PLAIN, gs, "nominal", None, 20.0 + PLAIN.upshift_after_s - 1)
    assert d.duty == 0.30
    gs, d = observe(PLAIN, gs, "nominal", None, 20.0 + PLAIN.upshift_after_s)
    assert d.duty == 1.0


def test_long_hot_hold_then_single_cool_reading_does_not_upshift() -> None:
    """Review M6: hysteresis is timed from the start of cooling, not from the last state change (budget off: the
    gate-aware budget of ADR-0014 would pause this long hot hold, see test_governor_budget.py)."""
    cfg = replace(IOS, max_hot_run_s=None)
    gs = GovernorState.start(cfg, "nominal", 0.0)
    gs, _ = observe(cfg, gs, "serious", None, 0.0)
    for t in range(30, 1800, 30):
        gs, _ = observe(cfg, gs, "serious", None, float(t))
    gs, d = observe(cfg, gs, "nominal", None, 1800.0)
    assert d.duty == 0.30


def test_reheat_resets_cooling_timer() -> None:
    gs = GovernorState.start(PLAIN, "serious", 0.0)
    gs, _ = observe(PLAIN, gs, "nominal", None, 500.0)
    gs, _ = observe(PLAIN, gs, "serious", None, 560.0)
    gs, d = observe(PLAIN, gs, "nominal", None, 500.0 + PLAIN.upshift_after_s)
    assert d.duty == 0.30


def test_heating_downshifts_immediately() -> None:
    gs = GovernorState.start(ANDROID, "none", 0.0)
    _, d = observe(ANDROID, gs, "severe", None, 0.5)
    assert d.duty == 0.3 and d.save_checkpoint


# --- C10 headroom ------------------------------------------------------------------------------------------------------
def test_android_headroom_preemptive_throttle() -> None:
    gs = GovernorState.start(ANDROID, "none", 0.0)
    _, d = observe(ANDROID, gs, "none", 0.95, 1.0)
    assert d.duty == ANDROID.duty["moderate"]
    _, d = observe(ANDROID, gs, "none", 0.5, 1.0)
    assert d.duty == 1.0


def test_ios_ignores_headroom() -> None:
    _, d = observe(IOS, GovernorState.start(IOS, "nominal", 0.0), "nominal", 0.99, 1.0)
    assert d.duty == 1.0


# --- C11 replan -------------------------------------------------------------------------------------------------------
def test_repeated_serious_events_request_replan() -> None:
    gs = GovernorState.start(PLAIN, "nominal", 0.0)
    t = 0.0
    for _ in range(PLAIN.replan_after_serious_events):
        t += 1000
        gs, d = observe(PLAIN, gs, "serious", None, t)
        t += 1000
        gs, d = observe(PLAIN, gs, "nominal", None, t)
        t += PLAIN.upshift_after_s
        gs, d = observe(PLAIN, gs, "nominal", None, t)  # cooling held long enough => back to nominal
    assert gs.serious_events == PLAIN.replan_after_serious_events
    assert d.replan


def test_staying_serious_counts_once() -> None:
    gs = GovernorState.start(IOS, "nominal", 0.0)
    for t in (1.0, 2.0, 3.0):
        gs, _ = observe(IOS, gs, "serious", None, t)
    assert gs.serious_events == 1


@settings(max_examples=200, deadline=None)
@given(seq=st.lists(st.sampled_from(["none", "light", "moderate", "severe", "critical", "emergency"]), min_size=1,
                    max_size=40))  # fmt: skip
def test_duty_never_exceeds_table_for_current_report(seq: list[str]) -> None:
    """Safety property: whatever hysteresis does, duty is never above what the hotter of (reported, held) allows."""
    gs = GovernorState.start(ANDROID, "none", 0.0)
    for k, s in enumerate(seq):
        gs, d = observe(ANDROID, gs, s, None, float(k * 7))
        assert d.duty <= ANDROID.duty[s]
        assert d.duty <= ANDROID.duty[gs.state]


# --- non-finite readings are not "enough storage" (NaN compares False with every threshold) -----------------------
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_power_snapshot_rejects_non_finite_storage(bad: float) -> None:
    with pytest.raises(ValueError):
        PowerSnapshot(charging=True, user_idle=True, battery_pct=80, low_power_mode=False, free_storage_gb=bad,
                      in_window=True)  # fmt: skip


@pytest.mark.parametrize("kw", [{"min_free_storage_gb": float("nan")}, {"min_free_storage_gb": float("inf")},
                                {"min_battery_pct": float("nan")}])  # fmt: skip
def test_power_policy_rejects_non_finite_thresholds(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PowerPolicy(**kw)
