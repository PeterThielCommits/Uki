"""Many nights on the emulated phone, with and without the resilience policy.

The night's work is given in DEVICE minutes (measured lab minutes times a slowdown the caller chooses); the loop adds
the hazards of `emulator.emulate_night` and, for the policy arm, the real `runtime.resilience` advice. Every parameter is
an [ASSUMPTION] until Gate 2 devices are measured.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from uki.devices.emulator import THERMAL, UNPLUGGED, WINDOW, Environment, ThermalRC, emulate_night
from uki.runtime.night import PHASES
from uki.runtime.resilience import BatteryForecast, advise, apply_advice

JITTER_C = 1.5  # ambient temperature jitter between nights (same as the resilience simulation)


@dataclass(frozen=True)
class DeviceWork:
    step_min: float  # device minutes per training step at duty 1.0
    guard_min: float  # device minutes of the Guard at duty 1.0 (only when a night trains)
    steps: int = 40
    duty: float = 0.5
    floor_pct: float = 40.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.step_min) and self.step_min > 0 and math.isfinite(self.guard_min) and self.guard_min >= 0):
            raise ValueError("step_min must be positive and guard_min non-negative")
        if self.steps < 1 or not 0 < self.duty <= 1 or not 0 <= self.floor_pct <= 100:
            raise ValueError("steps >= 1, duty in (0, 1], floor within 0-100")

    def busy_min(self, steps: int) -> float:
        return 0.0 if steps <= 0 else steps * self.step_min + self.guard_min


@dataclass(frozen=True)
class LoopResult:
    nights: int
    completed: int  # trained and finished all the way through the Guard
    thermal_aborts: int
    window_aborts: int
    unplug_aborts: int
    flat_mornings: int  # morning battery below the floor
    mean_wall_h: float
    max_peak_c: float


def _capped_steps(steps: int, work: DeviceWork, env: Environment, duty: float) -> int:
    """Largest step count whose night (steps plus the Guard) keeps the projected morning battery above the floor."""
    forecast = BatteryForecast(env.start_pct, env.charge_pct_h, env.drain_pct_h * duty / 0.5, work.floor_pct)
    hours = forecast.hours_until_floor()
    if math.isinf(hours):
        return steps
    room = hours * 60 * duty - work.guard_min  # busy minutes the battery allows, minus the Guard
    return min(steps, max(0, int(room / work.step_min)))


def run_nights(env: Environment, work: DeviceWork, rc: ThermalRC, nights: int, rng: random.Random, policy: bool,
               ) -> LoopResult:  # fmt: skip
    if nights < 1:
        raise ValueError("nights must be >= 1")
    history: list[dict[str, object]] = []
    completed = thermal = window = unplug = flat = 0
    wall_total, peak = 0.0, 0.0
    for _ in range(nights):
        steps, duty = work.steps, work.duty
        if policy:
            steps, duty = apply_advice(work.steps, work.duty, advise(history))
            steps = _capped_steps(steps, work, env, duty) if steps > 0 else 0
        out = emulate_night(work.busy_min(steps), duty, env, rc, ambient_jitter_c=rng.gauss(0.0, JITTER_C),
                            unplug_u=rng.random())  # fmt: skip
        history.append({"completed": list(PHASES) if out.abort is None else list(PHASES[:5]), "abort_reason": out.abort})
        completed += out.abort is None and steps > 0
        thermal += out.abort == THERMAL
        window += out.abort == WINDOW
        unplug += out.abort == UNPLUGGED
        flat += out.morning_pct < work.floor_pct
        wall_total += out.wall_min / 60
        peak = max(peak, out.peak_c)
    return LoopResult(nights, completed, thermal, window, unplug, flat, wall_total / nights, peak)
