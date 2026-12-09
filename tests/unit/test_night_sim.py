"""U7: [SIMULATION] closed-loop thermal model + governor (C29). Tests check the simulator, not any phone."""

import pytest

from uki.runtime.sim import ThermalModel, required_tps, simulate_night
from uki.runtime.thermal import ANDROID, IOS


def test_cool_device_runs_full_duty() -> None:
    m = ThermalModel(heat_c_per_min_full=0.01)
    r = simulate_night(IOS, m, minutes=60, tps=100.0)
    assert r.minutes_by_state.get("nominal", 0) == pytest.approx(60, abs=0.5)
    assert r.tokens == pytest.approx(100 * 3600, rel=0.01)


def test_hot_device_is_throttled_and_never_stays_critical() -> None:
    m = ThermalModel(heat_c_per_min_full=1.5, tau_min=20.0)
    r = simulate_night(IOS, m, minutes=270, tps=100.0)
    assert r.tokens < 100 * 270 * 60
    assert r.max_temp_c < m.thresholds_c[-1] + 2.0  # governor caps the excursion
    assert r.minutes_by_state.get("critical", 0) < 30


def test_open_loop_would_overheat() -> None:
    m = ThermalModel(heat_c_per_min_full=1.5, tau_min=20.0)
    gov = simulate_night(IOS, m, 270, 100.0)
    raw = simulate_night(IOS, m, 270, 100.0, governed=False)
    assert raw.max_temp_c > gov.max_temp_c
    assert raw.minutes_by_state.get("critical", 0) > gov.minutes_by_state.get("critical", 0)


def test_android_config_runs() -> None:
    r = simulate_night(ANDROID, ThermalModel(states=ANDROID.levels[:5], thresholds_c=(36.0, 39.0, 42.0, 46.0)), 120, 50.0)
    assert r.tokens > 0 and sum(r.minutes_by_state.values()) == pytest.approx(120, abs=0.5)


def test_required_tps() -> None:
    assert required_tps(100_000, train_min=270, duty=0.6) == pytest.approx(100_000 / (270 * 60 * 0.6))
    with pytest.raises(ValueError):
        required_tps(1, 0, 1.0)


def test_model_validation() -> None:
    with pytest.raises(ValueError):
        ThermalModel(tau_min=0)
    with pytest.raises(ValueError):
        ThermalModel(thresholds_c=(40.0, 35.0, 45.0))
