"""Next-night resilience: overheating, lost charger, short OS windows, low storage, broken state, morning battery."""

from __future__ import annotations

import math

import pytest

from uki.runtime.night import PHASES
from uki.runtime.resilience import (
    TIPS,
    Advice,
    BatteryForecast,
    ResiliencePolicy,
    advise,
    apply_advice,
    battery_cap_steps,
)

OK = {"completed": list(PHASES), "abort_reason": None}


def ab(code: str) -> dict[str, object]:
    return {"completed": list(PHASES[:3]), "abort_reason": code}


def test_clean_history_changes_nothing() -> None:
    assert advise([OK] * 7) == Advice()
    assert advise([]) == Advice()


def test_each_thermal_abort_lowers_duty_down_to_a_floor() -> None:
    assert advise([ab("E_THERMAL_CRITICAL"), OK]).duty_scale == pytest.approx(0.8)
    assert advise([ab("E_THERMAL_CRITICAL"), OK, ab("E_THERMAL_CRITICAL"), OK]).duty_scale == pytest.approx(0.64)
    hot = advise([ab("E_THERMAL_CRITICAL"), OK] * 3)
    assert hot.duty_scale == pytest.approx(0.512) and "TIP_COOL_PLACE" in hot.tips and hot.mode_override is None
    assert advise([ab("E_THERMAL_CRITICAL"), OK] * 3 + [ab("E_THERMAL_CRITICAL")]).duty_scale == 0.5  # 4 in 7


def test_a_thermal_streak_stops_local_training_until_a_clean_night() -> None:
    streak = [OK, ab("E_THERMAL_CRITICAL"), ab("E_THERMAL_CRITICAL")]
    assert advise(streak).mode_override == "rag_skills_only"
    assert advise(streak, companion_available=True).mode_override == "companion"
    assert advise([*streak, OK]).mode_override is None  # recovered, duty still reduced
    assert advise([*streak, OK]).duty_scale == pytest.approx(0.64)


def test_lost_charger_shortens_nights_and_tips_after_three() -> None:
    two = advise([ab("E_NOT_CHARGING"), ab("E_LOW_BATTERY")])
    assert two.steps_scale == pytest.approx(0.75) and "TIP_CHARGE_AT_NIGHT" not in two.tips
    three = advise([ab("E_NOT_CHARGING")] * 3)
    assert "TIP_CHARGE_AT_NIGHT" in three.tips and three.mode_override is None


def test_os_window_aborts_shorten_the_night_to_a_floor() -> None:
    assert advise([ab("E_OS_EXPIRED")]).steps_scale == pytest.approx(0.75)
    assert advise([ab("E_WINDOW_EXHAUSTED"), ab("E_OS_EXPIRED")]).steps_scale == pytest.approx(0.5625)
    assert advise([ab("E_OS_EXPIRED")] * 7).steps_scale == 0.25


def test_user_active_repeatedly_suggests_moving_the_window() -> None:
    assert "TIP_SHIFT_WINDOW" in advise([ab("E_USER_ACTIVE")] * 3).tips


def test_low_storage_skips_training_tonight() -> None:
    a = advise([OK, ab("E_LOW_STORAGE")])
    assert a.skip_training and "TIP_FREE_STORAGE" in a.tips
    assert not advise([ab("E_LOW_STORAGE"), OK]).skip_training


def test_two_broken_nights_in_a_row_cool_down_on_rag() -> None:
    a = advise([ab("E_CHECKPOINT_CORRUPT"), ab("E_BACKEND_ERROR")])
    assert a.skip_training and a.mode_override == "rag_skills_only"
    assert not advise([ab("E_BACKEND_ERROR"), OK]).skip_training


@pytest.mark.parametrize("bad", [{"completed": [], "abort_reason": None}, {"abort_reason": "rm -rf"},
                                 {"abort_reason": ["x"]}, {}])  # fmt: skip
def test_malformed_reports_count_as_broken_not_as_fine(bad: dict[str, object]) -> None:
    assert advise([bad, bad]).skip_training


def test_only_the_lookback_window_counts() -> None:
    old = [ab("E_THERMAL_CRITICAL")] * 3 + [OK] * 7
    assert advise(old) == Advice()


def test_tips_and_reasons_are_closed_codes() -> None:
    a = advise([ab(c) for c in ("E_THERMAL_CRITICAL", "E_NOT_CHARGING", "E_NOT_CHARGING", "E_NOT_CHARGING",
                                "E_USER_ACTIVE", "E_USER_ACTIVE", "E_USER_ACTIVE")])  # fmt: skip
    assert set(a.tips) <= set(TIPS) and all(c.startswith("E_") for c in a.because)


def test_policy_validation() -> None:
    with pytest.raises(ValueError):
        ResiliencePolicy(thermal_duty_factor=0)
    with pytest.raises(ValueError):
        ResiliencePolicy(lookback=0)


# --- morning battery -------------------------------------------------------------------------------------------------
def test_a_charger_that_keeps_up_never_caps() -> None:
    f = BatteryForecast(battery_pct=50, charge_pct_per_h=20, train_drain_pct_per_h=15)
    assert math.isinf(f.hours_until_floor()) and battery_cap_steps(400, 30, f) == 400


def test_a_weak_charger_caps_work_so_the_phone_wakes_above_the_floor() -> None:
    f = BatteryForecast(battery_pct=70, charge_pct_per_h=5, train_drain_pct_per_h=20, floor_pct=40)
    assert f.hours_until_floor() == pytest.approx(2.0)
    cap = battery_cap_steps(1000, 30, f)
    assert cap == 240
    assert f.battery_pct - (cap * 30 / 3600) * 15 >= f.floor_pct


def test_already_at_the_floor_without_net_charge_means_no_training() -> None:
    f = BatteryForecast(battery_pct=35, charge_pct_per_h=10, train_drain_pct_per_h=10, floor_pct=40)
    assert battery_cap_steps(100, 30, f) == 0


@pytest.mark.parametrize("kw", [{"battery_pct": math.nan}, {"battery_pct": 101}, {"charge_pct_per_h": -1},
                                {"train_drain_pct_per_h": math.inf}, {"floor_pct": -5}])  # fmt: skip
def test_forecast_rejects_nan_and_out_of_range(kw: dict[str, float]) -> None:
    base = {"battery_pct": 60.0, "charge_pct_per_h": 10.0, "train_drain_pct_per_h": 5.0}
    with pytest.raises(ValueError):
        BatteryForecast(**{**base, **kw})


def test_cap_steps_validates_inputs() -> None:
    f = BatteryForecast(60, 10, 5)
    for steps, step_s in ((-1, 30.0), (10, 0.0), (10, math.nan)):
        with pytest.raises(ValueError):
            battery_cap_steps(steps, step_s, f)


def test_apply_advice() -> None:
    assert apply_advice(40, 0.5, Advice()) == (40, 0.5)
    assert apply_advice(40, 0.5, Advice(duty_scale=0.8, steps_scale=0.25)) == (10, pytest.approx(0.4))
    assert apply_advice(2, 0.5, Advice(steps_scale=0.25)) == (1, 0.5)
    assert apply_advice(40, 0.5, Advice(skip_training=True))[0] == 0
    assert apply_advice(40, 0.5, Advice(mode_override="companion"))[0] == 0
    with pytest.raises(ValueError):
        apply_advice(0, 0.5, Advice())
    with pytest.raises(ValueError):
        apply_advice(10, math.nan, Advice())


def test_simulation_suite_is_registered_and_cheap() -> None:
    from uki import cli

    assert (cli.ROOT / "benchmarks" / cli.SUITES["s3-resilience-sim"]).is_file()
    assert "s3-resilience-sim" in cli.ALL
