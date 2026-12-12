"""Review 5: the emulator charges until the unplug; a bad seed changes no RNG."""

import os

import pytest

from uki.core.seeds import seed_everything
from uki.devices.emulator import Environment, emulate_night


# --- emulator: the charger charges until the moment it is pulled ---------------------------------------------------
def test_unplug_abort_counts_charging_before_the_unplug() -> None:
    env = Environment(unplug_per_h=1.0)
    o = emulate_night(300, 0.5, env, unplug_u=0.3)
    assert o.abort == "E_NOT_CHARGING"
    ran = o.progress * o.wall_min
    expected = env.start_pct + (env.charge_pct_h - env.drain_pct_h) * ran / 60
    assert o.morning_pct == pytest.approx(expected)
    assert o.morning_pct > env.start_pct


# --- seeds: a bad seed changes nothing ------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [-1, 2**32, True, 1.5])
def test_bad_seed_is_refused_before_any_rng_is_touched(bad: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "7")
    with pytest.raises(ValueError):
        seed_everything(bad)  # type: ignore[arg-type]
    assert os.environ["PYTHONHASHSEED"] == "7"
