"""Phone emulator (closed loop of a night on an assumed phone): pure model, evals S3-mvp.md C83–C85.

Every parameter is an [ASSUMPTION] until Gate 2 devices are measured; these tests pin the arithmetic, not the phone."""

from __future__ import annotations

import math

import pytest

from uki.devices.emulator import (
    Environment,
    ThermalRC,
    device_minutes,
    emulate_night,
    fit_grid,
    max_slowdown,
)

RC = ThermalRC()
COOL = Environment()


def test_rc_temperature_starts_at_start_and_rises_to_the_steady_state() -> None:
    assert RC.temp_at(22.0, 0.5, 0.0) == pytest.approx(30.0)
    steady = 22.0 + 0.8 * 0.5 * 30.0  # ambient + heat · duty · tau
    assert RC.temp_at(22.0, 0.5, 10_000.0) == pytest.approx(steady)
    assert RC.temp_at(22.0, 0.5, 30.0) < RC.temp_at(22.0, 0.5, 60.0)


def test_minutes_to_critical_is_infinite_when_the_steady_state_is_below_it() -> None:
    assert math.isinf(RC.minutes_to_critical(22.0, 0.5))  # 22 + 12 = 34 < 46
    t = RC.minutes_to_critical(34.5, 0.5)  # 34.5 + 12 = 46.5 > 46
    assert math.isfinite(t) and RC.temp_at(34.5, 0.5, t) == pytest.approx(46.0, abs=1e-6)
    assert RC.minutes_to_critical(60.0, 0.5) < t  # a hotter room reaches the limit sooner


def test_a_cool_room_night_completes_and_reports_a_morning_battery() -> None:
    o = emulate_night(busy_min=60.0, duty=0.5, env=COOL)
    assert o.abort is None and o.progress == 1.0 and o.wall_min == pytest.approx(120.0)
    assert o.peak_c < 46.0 and 0 < o.morning_pct <= 100.0


def test_a_hot_room_night_aborts_for_heat_with_partial_progress() -> None:
    o = emulate_night(busy_min=400.0, duty=0.5, env=Environment(ambient_c=34.5))
    assert o.abort == "E_THERMAL_CRITICAL" and 0 < o.progress < 1 and o.peak_c == pytest.approx(46.0, abs=1e-6)


def test_the_os_window_ends_a_night_that_is_too_long() -> None:
    o = emulate_night(busy_min=200.0, duty=0.5, env=Environment(window_h=1.5))
    assert o.abort == "E_OS_EXPIRED" and o.progress == pytest.approx(90.0 / 400.0)


def test_an_unplugged_charger_ends_the_night_and_stops_charging() -> None:
    env = Environment(unplug_per_h=2.0)
    early = emulate_night(busy_min=300.0, duty=0.5, env=env, unplug_u=0.1)  # unplug at ~3 min of a 600-min night
    assert early.abort == "E_NOT_CHARGING" and early.progress < 0.05
    now = emulate_night(busy_min=30.0, duty=0.5, env=env, unplug_u=0.0)  # u = 0: the charger is gone at minute 0
    assert now.abort == "E_NOT_CHARGING" and now.progress == 0.0
    assert emulate_night(busy_min=30.0, duty=0.5, env=COOL, unplug_u=0.0).abort is None  # no unplugging in this room


def test_weak_charger_drains_the_battery_and_it_never_goes_below_zero() -> None:
    env = Environment(start_pct=30.0, charge_pct_h=1.0, drain_pct_h=40.0)
    assert emulate_night(busy_min=240.0, duty=0.5, env=env).morning_pct == 0.0


def test_no_work_means_the_phone_only_charges() -> None:
    o = emulate_night(busy_min=0.0, duty=0.5, env=Environment(start_pct=50.0, charge_pct_h=5.0, window_h=6.0))
    assert o.abort is None and o.wall_min == 0.0 and o.morning_pct == pytest.approx(80.0)


@pytest.mark.parametrize("kw", [{"busy_min": -1.0}, {"busy_min": float("nan")}, {"duty": 0.0}, {"duty": 1.5},
                                {"unplug_u": 1.0}, {"unplug_u": -0.1}])
def test_bad_inputs_are_rejected(kw: dict[str, float]) -> None:
    args = {"busy_min": 10.0, "duty": 0.5, "env": COOL, **kw}
    with pytest.raises(ValueError):
        emulate_night(**args)  # type: ignore[arg-type]


@pytest.mark.parametrize("kw", [{"tau_min": 0.0}, {"heat_c_min": float("nan")}, {"crit_c": 20.0}, {"start_c": -300.0}])
def test_thermal_parameters_are_validated(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ThermalRC(**kw)


@pytest.mark.parametrize("kw", [{"window_h": 0.0}, {"start_pct": 101.0}, {"unplug_per_h": -1.0},
                                {"ambient_c": float("inf")}, {"charge_pct_h": -1.0}])
def test_environment_is_validated(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Environment(**kw)


def test_device_time_scales_linearly_and_break_even_follows() -> None:
    assert device_minutes(15.0, 10.0) == 150.0
    assert max_slowdown(lab_busy_min=15.0, window_min=360.0, duty=0.5) == pytest.approx(12.0)
    with pytest.raises(ValueError):
        device_minutes(15.0, 0.0)
    with pytest.raises(ValueError):
        max_slowdown(0.0, 360.0, 0.5)


def test_fit_grid_marks_fits_over_and_not_measured() -> None:
    g = fit_grid({"fp32/b4": 4.2, "bf16/b1": 1.6, "q4": None}, budgets=(2.0, 4.0))
    assert g == {"fp32/b4": {"2.0": "over", "4.0": "over"}, "bf16/b1": {"2.0": "fits", "4.0": "fits"},
                 "q4": {"2.0": "not_measured", "4.0": "not_measured"}}
    assert fit_grid({"x": 2.0}, (2.0,))["x"]["2.0"] == "fits"  # the budget itself still fits
    with pytest.raises(ValueError):
        fit_grid({"x": float("nan")}, (2.0,))
