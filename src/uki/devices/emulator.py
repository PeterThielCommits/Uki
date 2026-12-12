"""Closed loop of one night on an ASSUMED phone: RC heating, battery, charger, OS window, and the device slowdown.

Everything here is an [ASSUMPTION] until Gate 2 devices are measured: the model explores what the night needs from a
phone and where it breaks; it never proves that a phone passes. The workload comes from outside (measured lab minutes
scaled by a slowdown factor), so the emulator contains no guess about how fast a phone is.

Same hazard model as `benchmarks/s3_resilience_sim.py` (RC with tau 30 min, 0.8 °C/min at full duty, critical 46 °C),
but driven by minutes of work rather than an assumed step time, and with the peak temperature reported.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

THERMAL = "E_THERMAL_CRITICAL"
UNPLUGGED = "E_NOT_CHARGING"
WINDOW = "E_OS_EXPIRED"


def _finite(*vs: float) -> bool:
    return all(math.isfinite(v) for v in vs)


@dataclass(frozen=True)
class ThermalRC:
    tau_min: float = 30.0
    heat_c_min: float = 0.8  # °C per minute at duty 1.0
    start_c: float = 30.0
    crit_c: float = 46.0

    def __post_init__(self) -> None:
        if not _finite(self.tau_min, self.heat_c_min, self.start_c, self.crit_c):
            raise ValueError("thermal parameters must be finite")
        if self.tau_min <= 0 or self.heat_c_min <= 0 or not -100 < self.start_c < self.crit_c:
            raise ValueError("tau and heat must be positive and start below critical")

    def temp_at(self, ambient_c: float, duty: float, t_min: float) -> float:
        decay = math.exp(-t_min / self.tau_min)
        return ambient_c + (self.start_c - ambient_c) * decay + self.heat_c_min * duty * self.tau_min * (1 - decay)

    def minutes_to_critical(self, ambient_c: float, duty: float) -> float:
        """Minutes until the model crosses `crit_c`; inf if its steady state stays below (start is below crit by
        construction, so the crossing exists exactly when the steady state is above it)."""
        rise = self.heat_c_min * duty * self.tau_min
        if ambient_c + rise <= self.crit_c:
            return math.inf
        frac = (self.crit_c - ambient_c - rise) / (self.start_c - ambient_c - rise)  # e^(-t/tau) at the crossing, in (0, 1)
        return -self.tau_min * math.log(frac)


@dataclass(frozen=True)
class Environment:
    ambient_c: float = 22.0
    unplug_per_h: float = 0.0
    window_h: float = 6.0
    start_pct: float = 80.0
    charge_pct_h: float = 25.0
    drain_pct_h: float = 12.0  # while training at duty 0.5

    def __post_init__(self) -> None:
        if not _finite(self.ambient_c, self.unplug_per_h, self.window_h, self.start_pct, self.charge_pct_h,
                       self.drain_pct_h):  # fmt: skip
            raise ValueError("environment values must be finite")
        if self.window_h <= 0 or not 0 <= self.start_pct <= 100:
            raise ValueError("window must be positive and start battery within 0-100")
        if self.unplug_per_h < 0 or self.charge_pct_h < 0 or self.drain_pct_h < 0:
            raise ValueError("rates must be non-negative")


@dataclass(frozen=True)
class NightOutcome:
    abort: str | None  # closed code, None = finished
    progress: float  # share of the work done, 0..1
    wall_min: float
    peak_c: float
    morning_pct: float


def emulate_night(busy_min: float, duty: float, env: Environment, rc: ThermalRC | None = None, *,
                  ambient_jitter_c: float = 0.0, unplug_u: float = 0.5) -> NightOutcome:  # fmt: skip
    """One night of `busy_min` minutes of full-speed work at governor duty `duty`.

    `unplug_u` ∈ [0, 1) is the caller's uniform draw for the charger (0 = gone at minute 0)."""
    rc = rc or ThermalRC()
    if not math.isfinite(busy_min) or busy_min < 0:
        raise ValueError("busy_min must be finite and non-negative")
    if not 0 < duty <= 1:
        raise ValueError("duty must be in (0, 1]")
    if not 0 <= unplug_u < 1 or not math.isfinite(ambient_jitter_c):
        raise ValueError("unplug_u must be in [0, 1) and the jitter finite")
    amb = env.ambient_c + ambient_jitter_c
    if busy_min == 0:  # nothing to train: the phone just charges through the window
        return NightOutcome(None, 1.0, 0.0, amb if amb > rc.start_c else rc.start_c,
                            min(100.0, env.start_pct + env.charge_pct_h * env.window_h))  # fmt: skip
    wall = busy_min / duty
    t_unplug = -math.log(1 - unplug_u) * 60 / env.unplug_per_h if env.unplug_per_h > 0 else math.inf
    stop_at, code = min((rc.minutes_to_critical(amb, duty), THERMAL), (t_unplug, UNPLUGGED), (env.window_h * 60, WINDOW),
                        key=lambda x: x[0])  # fmt: skip
    ran = min(wall, stop_at)
    done = stop_at >= wall
    drain = env.drain_pct_h * duty / 0.5
    # the charger is attached for all `ran` minutes: an unplug abort ends the run exactly at the unplug moment
    morning = max(0.0, min(100.0, env.start_pct + (env.charge_pct_h - drain) * ran / 60))
    return NightOutcome(None if done else code, 1.0 if done else ran / wall, wall, rc.temp_at(amb, duty, ran), morning)


def device_minutes(lab_min: float, slowdown: float) -> float:
    """Minutes of the same work on a device `slowdown` times slower than the lab CPU (the slowdown is an input)."""
    if not _finite(lab_min, slowdown) or lab_min < 0 or slowdown <= 0:
        raise ValueError("lab minutes must be non-negative and the slowdown positive")
    return lab_min * slowdown


def max_slowdown(lab_busy_min: float, window_min: float, duty: float) -> float:
    """Largest slowdown at which the night still fits the window at this duty (before heat, charger and battery)."""
    if not _finite(lab_busy_min, window_min) or lab_busy_min <= 0 or window_min <= 0 or not 0 < duty <= 1:
        raise ValueError("busy and window minutes must be positive and duty in (0, 1]")
    return window_min * duty / lab_busy_min


def fit_grid(peaks_gb: Mapping[str, float | None], budgets: Sequence[float]) -> dict[str, dict[str, str]]:
    """Per configuration and per app memory budget: fits / over / not_measured (None = no measurement)."""
    out: dict[str, dict[str, str]] = {}
    for name, peak in peaks_gb.items():
        if peak is not None and (not math.isfinite(peak) or peak < 0):
            raise ValueError("a measured peak must be finite and non-negative")
        out[name] = {str(b): "not_measured" if peak is None else ("fits" if peak <= b else "over") for b in budgets}
    return out
