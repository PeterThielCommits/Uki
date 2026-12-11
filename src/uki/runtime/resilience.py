"""Next-night resilience policy: learn from how recent nights ended, and never leave the student with a flat phone.

`PowerPolicy` stops a night the moment a condition breaks (unplugged, hot, low battery, no storage, OS expiry) and the
chunk runner resumes it from the last checkpoint. That handles one night. This module handles the pattern across
nights, from the closed abort codes alone (no text, no timestamps of the user's life):

* repeated overheating → lower duty for the governor; after a streak, stop local training (companion if paired,
  otherwise RAG only) until a night completes cleanly;
* nights that keep losing the charger or the OS window → shorter nights, so a short charge still finishes one;
* low storage → skip training and ask the user to free space;
* repeated backend / checkpoint failures → one cool-down night on RAG only (a broken state is not retried forever);
* morning battery: even on a weak charger the phone can drain while training; `battery_cap_steps` caps the work so the
  projected battery at the end of the night stays above a floor.

Every threshold is a [PROPOSAL] until device logs (Gate 2) measure the real rates; all inputs are validated, and a NaN
never reads as "safe".
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from uki.core.errors import ErrorCode
from uki.runtime.night import PHASES

Mode = Literal["companion", "rag_skills_only"]
_THERMAL = {ErrorCode.E_THERMAL_CRITICAL.value}
_POWER = {ErrorCode.E_NOT_CHARGING.value, ErrorCode.E_LOW_BATTERY.value}
_WINDOW = {ErrorCode.E_WINDOW_EXHAUSTED.value, ErrorCode.E_OS_EXPIRED.value}
_BROKEN = {ErrorCode.E_BACKEND_ERROR.value, ErrorCode.E_CHECKPOINT_CORRUPT.value}

TIPS = ("TIP_COOL_PLACE", "TIP_CHARGE_AT_NIGHT", "TIP_SHIFT_WINDOW", "TIP_FREE_STORAGE")


@dataclass(frozen=True)
class ResiliencePolicy:
    lookback: int = 7  # nights
    thermal_duty_factor: float = 0.8  # per thermal abort in the lookback
    min_duty_scale: float = 0.5
    thermal_streak_stop: int = 2  # consecutive thermal aborts → no local training
    power_tip_after: int = 3
    window_steps_factor: float = 0.75
    min_steps_scale: float = 0.25
    user_active_tip_after: int = 3
    broken_streak_cooldown: int = 2

    def __post_init__(self) -> None:
        fractions = (self.thermal_duty_factor, self.min_duty_scale, self.window_steps_factor, self.min_steps_scale)
        counts = (self.lookback, self.thermal_streak_stop, self.power_tip_after, self.user_active_tip_after,
                  self.broken_streak_cooldown)  # fmt: skip
        if not all(0 < f <= 1 for f in fractions) or not all(isinstance(c, int) and c >= 1 for c in counts):
            raise ValueError("invalid ResiliencePolicy")


@dataclass(frozen=True)
class Advice:
    duty_scale: float = 1.0  # multiply the governor's duty
    steps_scale: float = 1.0  # multiply the night's train_steps
    mode_override: Mode | None = None  # None: the PlanSolver decides
    skip_training: bool = False
    tips: tuple[str, ...] = ()  # closed codes the app turns into a localized morning hint
    because: tuple[str, ...] = ()  # abort codes that drove the advice (closed A.7 set)


def _abort(report: Mapping[str, Any]) -> str | None:
    code = report.get("abort_reason")
    if code is None and list(report.get("completed", ())) != list(PHASES):
        return ErrorCode.E_BACKEND_ERROR.value  # a report that neither completed nor names a reason is not "fine"
    if code is None:
        return None
    return code if isinstance(code, str) and code in ErrorCode.__members__ else ErrorCode.E_BACKEND_ERROR.value


def _streak(codes: Sequence[str | None], kinds: set[str]) -> int:
    n = 0
    for c in reversed(codes):
        if c not in kinds:
            break
        n += 1
    return n


def advise(history: Sequence[Mapping[str, Any]], companion_available: bool = False,
           policy: ResiliencePolicy = ResiliencePolicy()) -> Advice:  # noqa: B008 - frozen  # fmt: skip
    """Advice for tonight from the NightReports of earlier nights (oldest first)."""
    codes = [_abort(r) for r in history[-policy.lookback :]]
    count = {name: sum(c in kinds for c in codes) for name, kinds in
             (("thermal", _THERMAL), ("power", _POWER), ("window", _WINDOW))}  # fmt: skip
    duty = max(policy.min_duty_scale, policy.thermal_duty_factor ** count["thermal"])
    steps = max(policy.min_steps_scale, policy.window_steps_factor ** (count["window"] + (count["power"] >= 2)))
    tips: list[str] = []
    mode: Mode | None = None
    skip = False
    if count["thermal"]:
        tips.append("TIP_COOL_PLACE")
    if _streak(codes, _THERMAL) >= policy.thermal_streak_stop:
        mode = "companion" if companion_available else "rag_skills_only"
    if count["power"] >= policy.power_tip_after:
        tips.append("TIP_CHARGE_AT_NIGHT")
    if sum(c == ErrorCode.E_USER_ACTIVE.value for c in codes) >= policy.user_active_tip_after:
        tips.append("TIP_SHIFT_WINDOW")
    if codes and codes[-1] == ErrorCode.E_LOW_STORAGE.value:
        tips.append("TIP_FREE_STORAGE")
        skip = True
    if _streak(codes, _BROKEN) >= policy.broken_streak_cooldown:
        mode, skip = "rag_skills_only", True
    because = tuple(sorted({c for c in codes if c is not None}))
    return Advice(round(duty, 6), round(steps, 6), mode, skip, tuple(tips), because)


@dataclass(frozen=True)
class BatteryForecast:
    battery_pct: float
    charge_pct_per_h: float  # what the charger adds with the screen off (measured per device; [PROPOSAL] until then)
    train_drain_pct_per_h: float  # what training draws on top of idle
    floor_pct: float = 40.0  # [PROPOSAL] the student must wake up with a usable phone

    def __post_init__(self) -> None:
        vals = (self.battery_pct, self.charge_pct_per_h, self.train_drain_pct_per_h, self.floor_pct)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("BatteryForecast values must be finite")
        if not (0 <= self.battery_pct <= 100 and 0 <= self.floor_pct <= 100):
            raise ValueError("percentages must be in [0, 100]")
        if self.charge_pct_per_h < 0 or self.train_drain_pct_per_h < 0:
            raise ValueError("rates must be >= 0")

    def hours_until_floor(self) -> float:
        """How long training can run before the projected battery hits the floor (inf when the charger keeps up)."""
        net = self.charge_pct_per_h - self.train_drain_pct_per_h
        if self.battery_pct <= self.floor_pct and net <= 0:
            return 0.0
        return math.inf if net >= 0 else (self.battery_pct - self.floor_pct) / -net


def battery_cap_steps(steps: int, step_s: float, forecast: BatteryForecast) -> int:
    """Largest number of steps (≤ `steps`) that keeps the projected morning battery above the floor."""
    if steps < 0 or not (math.isfinite(step_s) and step_s > 0):
        raise ValueError("steps >= 0 and step_s finite and > 0")
    hours = forecast.hours_until_floor()
    return steps if math.isinf(hours) else min(steps, int(hours * 3600 / step_s))


def apply_advice(train_steps: int, duty: float, advice: Advice) -> tuple[int, float]:
    """Tonight's steps and duty after the advice; at least one step when training runs at all."""
    if train_steps < 1 or not (math.isfinite(duty) and 0 < duty <= 1):
        raise ValueError("train_steps >= 1 and duty in (0, 1]")
    if advice.skip_training or advice.mode_override is not None:
        return 0, duty
    return max(1, int(train_steps * advice.steps_scale)), duty * advice.duty_scale
