"""Code review of c5dd24b..46ab746 (governor residual-risk work): every HIGH/MEDIUM finding pinned as a test."""

import math
from dataclasses import replace

import pytest

from uki.runtime.sim import ThermalModel, simulate_night
from uki.runtime.thermal import ANDROID, IOS, GovernorState, observe


def _run(cfg, trace, gs=None, batt=None):
    gs = gs or GovernorState.start(cfg, trace[0][1], float(trace[0][0]))
    out = []
    for k, (t, rep) in enumerate(trace):
        gs, d = observe(cfg, gs, rep, None, float(t), None if batt is None else batt[k])
        out.append((t, d, gs))
    return out


# H1: a carried budget must not switch the cautious first run off --------------------------------------------------------
def test_carried_budget_keeps_the_cautious_first_run() -> None:
    gs = GovernorState.start(IOS, "fair", 0.0, carried_budget_s=60.0)
    assert gs.budget(IOS) == 60.0 and not gs.calibrated
    _, d = observe(IOS, gs, "fair", None, 0.0)
    assert d.duty == IOS.duty["serious"]


def test_slow_cooler_stays_under_x_on_every_night_with_carry() -> None:
    """[SIMULATION] review repro: night 2 reached 12.0 min (> X) only because of the carry."""
    for heat, tau in ((3.0, 120.0), (2.0, 120.0)):
        budget = None
        for night in range(3):
            m = ThermalModel(heat_c_per_min_full=heat, tau_min=tau, ambient_c=22.0 + 2 * night)
            r = simulate_night(IOS, m, 270, 10.0, carried_budget_s=budget)
            budget = r.final_budget_s
            assert r.max_hot_run_min <= 10.0, (heat, tau, night, r.max_hot_run_min)


# H3: the battery stop is a real pause: checkpoint, hysteresis --------------------------------------------------------
def test_battery_stop_pauses_saves_and_resumes_only_after_holding_below_the_guard() -> None:
    g = ANDROID.battery_guard_c
    stop, below = g + ANDROID.battery_stop_margin_c, round(g - 0.1, 1)
    temps = [38.0, stop, stop - 0.1, stop, below, below, below, below, below, below]
    trace = [(t * 30, "none") for t in range(len(temps))]
    out = _run(ANDROID, trace, batt=temps)
    assert out[1][1].duty == 0.0 and out[1][1].save_checkpoint and out[1][2].battery_paused
    assert [d.duty for _, d, _ in out[2:4]] == [0.0, 0.0]  # no flapping at the stop line
    resumed = [t for t, d, _ in out if t > 30 and d.duty > 0]
    assert resumed and resumed[0] - 120 >= ANDROID.upshift_after_s


# M1: Z is a hard line at a 30 s cadence with 0.1 °C readings -------------------------------------------------------------
@pytest.mark.parametrize("ambient", [22.0, 26.0, 30.0])
@pytest.mark.parametrize("heat", [1.5, 3.0])
def test_android_battery_never_crosses_z_on_the_hot_grid(ambient: float, heat: float) -> None:
    from uki.runtime.sim import ANDROID_MODEL, simulate_soak

    for tau in (15.0, 30.0, 60.0, 120.0):
        m = replace(ANDROID_MODEL, heat_c_per_min_full=heat, tau_min=tau, ambient_c=ambient)
        n = simulate_soak(ANDROID, m, device_id="d4", os_name="android", night_index=0, planned_tokens=50_000,
                          tps=25.0, key_id="k-d4", key=bytes(range(32, 64)), max_minutes=240)  # fmt: skip
        assert max(s["battery_temp_c"] for s in n["samples"]) <= 42.0, (ambient, heat, tau)


# M2: fail-closed on a broken battery sensor; config must be finite ------------------------------------------------------
def test_non_finite_battery_reading_is_treated_as_hot() -> None:
    gs = GovernorState.start(ANDROID, "none", 0.0)
    for bad in (math.nan, math.inf):
        _, d = observe(ANDROID, gs, "none", None, 1.0, bad)
        assert d.duty == ANDROID.duty["severe"]
    _, d = observe(ANDROID, gs, "none", None, 1.0, None)  # no reading at all (iOS-like): guard not applicable
    assert d.duty == 1.0


@pytest.mark.parametrize("field", ["battery_guard_c", "cautious_first_run_s", "battery_stop_margin_c"])
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_config_rejects_non_finite_values(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        replace(ANDROID, **{field: value})


# M3: the cautious window counts one warm stretch, not wall time since the first warm blip ------------------------------
def test_an_early_warm_blip_does_not_use_up_the_cautious_window() -> None:
    trace = [(0, "nominal"), (30, "fair")] + [(t, "nominal") for t in range(60, 3600, 30)]
    trace += [(t, "fair") for t in range(3600, 3900, 30)]
    out = {t: d.duty for t, d, _ in _run(IOS, trace)}
    assert out[3630] == IOS.duty["serious"]


# M4: the dip guard must not hide serious events: replan still fires with the default config ------------------------------
def test_replan_fires_with_the_default_config() -> None:
    gs = GovernorState.start(IOS, "nominal", 0.0)
    t, d = 0.0, None
    for _ in range(IOS.replan_after_serious_events):
        t += 1000
        gs, d = observe(IOS, gs, "serious", None, t)
        t += 1000
        gs, d = observe(IOS, gs, "nominal", None, t)
        t += IOS.upshift_after_s
        gs, d = observe(IOS, gs, "nominal", None, t)
    assert gs.serious_events == IOS.replan_after_serious_events and d is not None and d.replan


def test_a_reheat_after_a_short_dip_is_one_event_not_two() -> None:
    trace = [(0, "serious"), (30, "fair"), (60, "serious")]
    assert _run(IOS, trace)[-1][2].serious_events == 1


def test_a_device_oscillating_below_hot_spends_the_cautious_window_once() -> None:
    """Per-stretch windows throttled such a device all night (night sim token share 0.959 -> 0.992 with this rule)."""
    # 60 s warm, 180 s cool (longer than upshift_after_s, so each warm stretch is a new stretch)
    trace = [(t, "fair" if t % 240 < 60 else "nominal") for t in range(0, 3600, 30)]
    late = [d.duty for t, d, _ in _run(IOS, trace) if t >= 1800 and t % 240 < 60]
    assert late and all(x == IOS.duty["fair"] for x in late)


# re-review 23f32d5 --------------------------------------------------------------------------------------------------------
def test_hysteresis_hold_after_a_blip_does_not_spend_the_cautious_window() -> None:
    """M-a: two 30 s warm blips must not release the cautious first run (the 120 s hold is not warm compute)."""
    trace = [(0, "nominal"), (30, "fair")] + [(t, "nominal") for t in range(60, 1000, 30)]
    trace += [(1000, "fair")] + [(t, "nominal") for t in range(1030, 3600, 30)]
    trace += [(t, "fair") for t in range(3600, 3900, 30)]
    out = {t: d.duty for t, d, _ in _run(IOS, trace)}
    assert out[3630] == IOS.duty["serious"]


def test_battery_pause_at_the_warm_level_does_not_spend_the_cautious_window() -> None:
    """M-b: paused (duty 0) at `moderate` is not warm compute; the first resumed warm reading is still cautious."""
    trace = [(t, "moderate") for t in range(0, 900, 30)]
    stop = ANDROID.battery_guard_c + ANDROID.battery_stop_margin_c
    batt = [stop if t < 600 else ANDROID.battery_guard_c - 0.5 for t, _ in trace]
    out = _run(ANDROID, trace, batt=batt)
    resumed = [(t, d.duty) for t, d, _ in out if t >= 600 and d.duty > 0]
    assert resumed and resumed[0][1] == ANDROID.duty["severe"]


def test_final_budget_is_what_the_governor_actually_holds() -> None:
    """LOW-4: an out-of-range or disabled carry is not handed on unclamped."""
    m = ThermalModel(heat_c_per_min_full=0.3, tau_min=15.0)  # never hot: never calibrates
    assert simulate_night(IOS, m, 30, 10.0, carried_budget_s=50_000.0).final_budget_s == IOS.target_hot_run_s
    off = replace(IOS, max_hot_run_s=None)
    assert simulate_night(off, m, 30, 10.0, carried_budget_s=200.0).final_budget_s is None
