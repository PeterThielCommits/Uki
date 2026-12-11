"""Many nights on the emulated phone, with and without the resilience policy; evals S3-mvp.md C84–C85."""

from __future__ import annotations

import random

import pytest

from uki.devices.emu_loop import DeviceWork, run_nights
from uki.devices.emulator import Environment, ThermalRC

RC = ThermalRC()
HOT = Environment(ambient_c=34.5)
COOL = Environment()


def work(**kw: float) -> DeviceWork:
    return DeviceWork(**{"step_min": 1.0, "guard_min": 10.0, "steps": 40, "duty": 0.5, **kw})  # type: ignore[arg-type]


def test_busy_minutes_are_train_plus_guard_and_zero_without_training() -> None:
    w = work()
    assert w.busy_min(40) == 50.0 and w.busy_min(0) == 0.0


def test_a_cool_room_completes_every_night_either_way() -> None:
    for policy in (False, True):
        r = run_nights(COOL, work(), RC, nights=10, rng=random.Random(1), policy=policy)
        assert r.completed == 10 and r.thermal_aborts == 0 and r.flat_mornings == 0


def test_the_hot_room_baseline_overheats_and_the_policy_overheats_less() -> None:
    w = work(step_min=4.0)  # 160 + 10 busy min at duty 0.5 = 340 wall min: long enough to heat up
    base = run_nights(HOT, w, RC, nights=30, rng=random.Random(7), policy=False)
    pol = run_nights(HOT, w, RC, nights=30, rng=random.Random(7), policy=True)
    assert base.thermal_aborts > 0 and pol.thermal_aborts < base.thermal_aborts
    assert pol.completed > base.completed


def test_runs_are_deterministic_for_a_seed() -> None:
    a = run_nights(HOT, work(step_min=4.0), RC, nights=15, rng=random.Random(3), policy=True)
    b = run_nights(HOT, work(step_min=4.0), RC, nights=15, rng=random.Random(3), policy=True)
    assert a == b


def test_a_slow_device_that_cannot_fit_the_window_never_completes() -> None:
    r = run_nights(Environment(window_h=1.0), work(step_min=10.0), RC, nights=5, rng=random.Random(0), policy=False)
    assert r.completed == 0 and r.window_aborts == 5


def test_a_weak_charger_is_protected_by_the_policy_not_by_the_baseline() -> None:
    env = Environment(start_pct=60.0, charge_pct_h=4.0, drain_pct_h=18.0)
    w = work(step_min=3.0)  # 130 busy min / 0.5 duty = 4.3 h of training
    base = run_nights(env, w, RC, nights=10, rng=random.Random(2), policy=False)
    pol = run_nights(env, w, RC, nights=10, rng=random.Random(2), policy=True)
    assert base.flat_mornings > pol.flat_mornings == 0


@pytest.mark.parametrize("kw", [{"step_min": 0.0}, {"guard_min": -1.0}, {"steps": 0}, {"duty": 0.0}, {"floor_pct": 120.0}])
def test_work_is_validated(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        work(**kw)


def test_zero_nights_is_rejected() -> None:
    with pytest.raises(ValueError):
        run_nights(COOL, work(), RC, nights=0, rng=random.Random(0), policy=False)


def test_phone_emu_suite_is_registered_and_explicit() -> None:
    from uki import cli

    assert (cli.ROOT / "benchmarks" / cli.SUITES["s3-phone-emu"]).is_file()
    assert "s3-phone-emu" not in cli.ALL  # heavy: real-model memory probes
