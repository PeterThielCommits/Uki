"""Gate-aware governor (ADR-0014): a hot run is stopped before Gate 2 could count it as overheating."""

from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.runtime.hotrun import HotRun
from uki.runtime.sim import ThermalModel, simulate_night
from uki.runtime.thermal import ANDROID, IOS, GovernorState, observe


def _run(cfg, trace):
    gs = GovernorState.start(cfg, trace[0][1], float(trace[0][0]))
    out = []
    for t, rep in trace:
        gs, d = observe(cfg, gs, rep, None, float(t))
        out.append((t, d, gs))
    return out


def test_defaults_carry_a_hot_run_budget_below_gate_x() -> None:
    for cfg in (IOS, ANDROID):
        assert cfg.max_hot_run_s == 60.0 and cfg.target_hot_run_s == 300.0 and cfg.hot_cool_break_s == 300.0


def test_continuous_serious_pauses_when_the_budget_is_spent() -> None:
    out = _run(IOS, [(t, "serious") for t in range(0, 900, 30)])
    duty = {t: d.duty for t, d, _ in out}
    assert duty[30] == 0.30 and duty[60] == 0.0 and all(duty[t] == 0.0 for t in range(60, 900, 30))
    t_pause = next(t for t, d, _ in out if d.duty == 0.0)
    assert next(d for t, d, _ in out if t == t_pause).save_checkpoint


def test_without_budget_behaviour_is_unchanged() -> None:
    out = _run(replace(IOS, max_hot_run_s=None), [(t, "serious") for t in range(0, 900, 30)])
    assert all(d.duty == 0.30 for _, d, _ in out)


def test_short_dip_does_not_refill_the_budget_but_real_cooling_does() -> None:
    cfg = replace(IOS, max_hot_run_s=300.0)
    trace = (
        [(t, "serious") for t in range(0, 240, 30)] + [(240, "fair")] + [(t, "serious") for t in range(270, 330, 30)]
    )
    assert _run(cfg, trace)[-1][1].duty == 0.0  # 300 s of heat with a 30 s dip
    trace = [(t, "serious") for t in range(0, 240, 30)] + [(t, "nominal") for t in range(240, 1200, 30)]
    trace += [(t, "serious") for t in range(1200, 1260, 30)]
    assert _run(cfg, trace)[-1][1].duty == 0.30


def test_budget_pause_ends_when_the_gate_would_call_the_run_over() -> None:
    trace = [(t, "serious") for t in range(0, 330, 30)] + [(t, "nominal") for t in range(330, 1200, 30)]
    out = _run(IOS, trace)
    resumed = [t for t, d, _ in out if t > 60 and d.duty > 0]
    assert resumed and resumed[0] == 330 + max(IOS.hot_cool_break_s, IOS.upshift_after_s)


def test_budget_pause_resumes_on_a_warm_device_that_never_reaches_the_coolest_level() -> None:
    """Review H: a device settling at `fair` is not hot; it must resume (before: paused for the rest of the night)."""
    trace = [(t, "serious") for t in range(0, 90, 30)] + [(t, "fair") for t in range(90, 3600, 30)]
    d = _run(IOS, trace)[-1][1]
    assert d.duty == IOS.duty["fair"]
    trace = [(t, "severe") for t in range(0, 90, 30)] + [(t, "light") for t in range(90, 3600, 30)]
    assert _run(ANDROID, trace)[-1][1].duty == ANDROID.duty["light"]
    critical = [(t, "critical") for t in range(0, 90, 30)] + [(t, "fair") for t in range(90, 3600, 30)]
    assert _run(IOS, critical)[-1][1].duty == 0.0  # a CRITICAL pause still waits for the coolest level


@settings(max_examples=200, deadline=None)
@given(st.lists(st.sampled_from(["nominal", "fair", "serious", "critical"]), min_size=1, max_size=120))
def test_never_trains_once_the_hot_run_reaches_the_budget(seq: list[str]) -> None:
    hr = HotRun.start()
    for t, _d, gs in _run(IOS, [(30 * i, s) for i, s in enumerate(seq)]):
        rep = seq[t // 30]
        hr = hr.update(IOS.level(rep) >= IOS.level(IOS.save_from), float(t), IOS.hot_cool_break_s)
        budget = gs.budget(IOS)
        assert budget is not None and IOS.min_hot_budget_s <= budget <= max(IOS.target_hot_run_s, IOS.max_hot_run_s)
        if hr.run_s(float(t)) >= budget:
            assert _d.duty == 0.0 and gs.paused


def test_simulation_reports_hot_runs_and_budget_shortens_them() -> None:
    hot = ThermalModel(heat_c_per_min_full=0.8, tau_min=60.0)
    v1 = simulate_night(replace(IOS, max_hot_run_s=None), hot, 270, 10.0)
    v2 = simulate_night(IOS, hot, 270, 10.0)
    assert v1.max_hot_run_min > 60 and v2.max_hot_run_min < v1.max_hot_run_min


def test_budget_self_calibrates_from_the_measured_run() -> None:
    cfg = replace(IOS, max_hot_run_s=300.0)
    # pause at 300 s; device stays hot until 540 s -> run R = 540; next = 300 × 300 / 540
    trace = [(t, "serious") for t in range(0, 540, 30)] + [(t, "nominal") for t in range(540, 1500, 30)]
    assert _run(cfg, trace)[-1][2].budget(cfg) == pytest.approx(300 * 300 / 540)
    trace = [(t, "serious") for t in range(0, 330, 30)] + [(t, "nominal") for t in range(330, 1500, 30)]
    assert _run(cfg, trace)[-1][2].budget(cfg) == pytest.approx(300 * 300 / 330)  # cool device earns more
    trace = [(t, "serious") for t in range(0, 90, 30)] + [(t, "nominal") for t in range(90, 1500, 30)]
    assert _run(IOS, trace)[-1][2].budget(IOS) == 120.0  # growth capped at ×2 per run (60 -> 120, not 280)
    trace = [(t, "serious") for t in range(0, 1500, 30)] + [(t, "nominal") for t in range(1500, 2400, 30)]
    assert _run(IOS, trace)[-1][2].budget(IOS) == IOS.min_hot_budget_s  # huge inertia: floor
    trace = [(t, "serious") for t in range(0, 330, 30)] + [(t, "nominal") for t in range(330, 600, 30)]
    assert _run(cfg, trace)[-1][2].budget(cfg) == 300.0  # run not yet over by the gate's rule: no update


def test_calibration_keeps_hot_runs_under_gate_x_in_simulation() -> None:
    """[SIMULATION] RC grid up to 2 °C/min and tau 120 min: every hot run stays within X = 10 min (ADR-0014)."""
    for heat in (0.5, 0.8, 1.0, 1.5, 2.0):
        for tau in (15.0, 30.0, 45.0, 60.0, 90.0, 120.0):
            r = simulate_night(IOS, ThermalModel(heat_c_per_min_full=heat, tau_min=tau), 270, 10.0)
            assert r.max_hot_run_min <= 10.0, (heat, tau, r.max_hot_run_min)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        replace(IOS, max_hot_run_s=0.0)
    with pytest.raises(ValueError):
        replace(IOS, hot_cool_break_s=-1.0)
    with pytest.raises(ValueError):
        replace(IOS, target_hot_run_s=30.0)  # below the floor


def test_sparse_readings_still_calibrate_from_the_finished_run() -> None:
    """Review: a hot reading arriving long after the run ended must not hide that run from calibration."""
    dense = [(t, "serious") for t in range(0, 600, 30)] + [(t, "nominal") for t in range(600, 1000, 30)]
    sparse = [(t, "serious") for t in range(0, 600, 30)] + [(1000, "serious"), (1030, "nominal")]
    assert _run(IOS, dense)[-1][2].budget(IOS) == _run(IOS, sparse)[-1][2].budget(IOS) == IOS.min_hot_budget_s


def test_critical_resume_cannot_be_shorter_than_the_cool_break() -> None:
    with pytest.raises(ValueError):
        replace(IOS, critical_resume_after_s=60.0)
    assert replace(IOS, critical_resume_after_s=60.0, max_hot_run_s=None).critical_resume_after_s == 60.0


def test_carried_budget_is_clamped_and_used_from_the_start() -> None:
    gs = GovernorState.start(IOS, "nominal", 0.0, carried_budget_s=200.0)
    assert gs.budget(IOS) == 200.0
    assert GovernorState.start(IOS, "nominal", 0.0, carried_budget_s=10_000.0).budget(IOS) == IOS.target_hot_run_s
    assert GovernorState.start(IOS, "nominal", 0.0, carried_budget_s=1.0).budget(IOS) == IOS.min_hot_budget_s
    off = replace(IOS, max_hot_run_s=None)
    assert GovernorState.start(off, "nominal", 0.0, carried_budget_s=200.0).budget(off) is None
    with pytest.raises(ValueError):
        GovernorState.start(IOS, "nominal", 0.0, carried_budget_s=float("nan"))


def test_critical_pause_inside_a_long_run_shrinks_the_budget() -> None:
    cfg = replace(IOS, max_hot_run_s=600.0)  # the OS reports critical at 450 s, before the budget is reached
    trace = [(t, "serious") for t in range(0, 450, 30)] + [(t, "critical") for t in range(450, 900, 30)]
    trace += [(t, "nominal") for t in range(900, 1500, 30)]
    assert _run(cfg, trace)[-1][2].budget(cfg) == pytest.approx(600 * 300 / 900)  # run 900 s; was never measured


def test_dip_guard_keeps_the_hot_duty_when_a_reheat_would_overrun_the_budget() -> None:
    """Review case C: hot 0-270 s, cool dip from 300 s. A re-heat in the dip would merge into a run already >= the
    budget, so the dip keeps the hot duty until the run has ended by the gate's rule (300 s break)."""
    cfg = replace(IOS, max_hot_run_s=300.0, cautious_first_run_s=None)
    trace = [(t, "serious") for t in range(0, 300, 30)] + [(t, "fair") for t in range(300, 660, 30)]
    out = {t: d.duty for t, d, _ in _run(cfg, trace)}
    assert out[450] == IOS.duty["serious"] and out[630] == IOS.duty["fair"]
    off = {t: d.duty for t, d, _ in _run(replace(cfg, dip_guard=False), trace)}
    assert off[450] == IOS.duty["fair"]  # before: full warm duty in the dip, which re-heats the device
    short = [(0, "serious"), (30, "fair")] + [(t, "fair") for t in range(60, 400, 30)]  # 30 s blip: no guard
    assert {t: d.duty for t, d, _ in _run(cfg, short)}[180] == IOS.duty["fair"]


def test_cautious_first_run_only_on_an_uncalibrated_night_and_only_for_its_window() -> None:
    trace = [(t, "fair") for t in range(0, 900, 30)]
    out = {t: d.duty for t, d, _ in _run(IOS, trace)}
    assert out[0] == out[270] == IOS.duty["serious"] and out[300] == out[870] == IOS.duty["fair"]
    gs = GovernorState.start(IOS, "fair", 0.0, carried_budget_s=120.0)  # a carried budget keeps it cautious (review H1)
    _, d = observe(IOS, gs, "fair", None, 0.0)
    assert d.duty == IOS.duty["serious"]
    off = replace(IOS, cautious_first_run_s=None)
    assert {t: d.duty for t, d, _ in _run(off, trace)}[0] == IOS.duty["fair"]
    with pytest.raises(ValueError):
        replace(IOS, cautious_first_run_s=-1.0)


def test_simulation_grid_hot_runs_stay_at_or_below_9_min_including_the_slow_cooler() -> None:
    """[SIMULATION] the former exception (3 °C/min, τ 120: 13 min) is closed by the cautious first run."""
    for heat in (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0):
        for tau in (15.0, 30.0, 45.0, 60.0, 90.0, 120.0):
            r = simulate_night(IOS, ThermalModel(heat_c_per_min_full=heat, tau_min=tau), 270, 10.0)
            assert r.max_hot_run_min <= 9.0, (heat, tau, r.max_hot_run_min)


def test_battery_guard_keeps_android_under_gate_z() -> None:
    """Gate 2 Z (battery temperature) is a hard line: at the guard compute at the hot duty; at guard + margin pause
    (checkpoint, test_governor_review2.py covers the resume hysteresis)."""
    g, stop = ANDROID.battery_guard_c, ANDROID.battery_guard_c + ANDROID.battery_stop_margin_c
    gs = GovernorState.start(ANDROID, "none", 0.0)
    _, d = observe(ANDROID, gs, "none", None, 1.0, battery_temp_c=g - 0.1)
    assert d.duty == 1.0
    _, d = observe(ANDROID, gs, "none", None, 1.0, battery_temp_c=g)
    assert d.duty == ANDROID.duty["severe"]
    gs2, d = observe(ANDROID, gs, "none", None, 1.0, battery_temp_c=stop)
    assert d.duty == 0.0 and d.save_checkpoint and gs2.battery_paused
    _, d = observe(IOS, GovernorState.start(IOS, "nominal", 0.0), "nominal", None, 1.0, battery_temp_c=50.0)
    assert d.duty == 1.0  # iOS exposes no battery temperature; the guard is off there
    with pytest.raises(ValueError):
        replace(ANDROID, battery_stop_margin_c=0.0)


def test_simulated_android_nights_stay_under_z() -> None:
    """[SIMULATION, battery temp = device temp ASSUMPTION] the hot Android profile stays under Z = 42 °C and still
    finishes 100k tokens at ambient 24 °C; at 26 °C it does not fit the 6 h window (reported risk, not hidden)."""
    from uki.runtime.sim import ANDROID_MODEL, simulate_soak

    outcome = {}
    for amb in (24.0, 26.0):
        m = replace(ANDROID_MODEL, heat_c_per_min_full=1.5, tau_min=60.0, ambient_c=amb)
        n = simulate_soak(ANDROID, m, device_id="d4", os_name="android", night_index=0, planned_tokens=100_000,
                          tps=25.0, key_id="k-d4", key=bytes(range(32, 64)))  # fmt: skip
        assert max(s["battery_temp_c"] for s in n["samples"]) <= 42.0
        outcome[amb] = n["outcome"]["completed"]
    assert outcome == {24.0: True, 26.0: False}
