"""Thermal governor (8.7, Appendix F.1) as a pure function: (config, state, OS report, headroom, now) -> directive.

Heating downshifts immediately; cooling upshifts only after the cooler reading has held for `upshift_after_s`
(hysteresis timed from when cooling started, reset by any hotter reading). Duty 0 => save a
checkpoint and pause until the coolest state has held for `critical_resume_after_s`. Unknown OS states count as hottest.
Gate-aware budget (ADR-0014): once the current hot run (uki.runtime.hotrun — the definition Gate 2 measures) reaches
the budget (initially `max_hot_run_s`), the governor pauses the same way, so a night is stopped before it can
overheat by the gate's rule. Self-calibration: once the paused run has really ended (cool for `hot_cool_break_s`),
the governor knows the run length R the gate would count — budget plus the device's thermal inertia — and corrects
the next budget multiplicatively: budget × target / R (growth ≤ ×2 per run).
State names and levels: iOS ProcessInfo.ThermalState, Android PowerManager.THERMAL_STATUS_* (SOURCES S-17, S-18).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from uki.runtime.hotrun import DEFAULT_COOL_BREAK_S, HotRun


@dataclass(frozen=True)
class GovernorConfig:
    levels: tuple[str, ...]  # coolest -> hottest
    duty: Mapping[str, float]
    save_from: str  # entering this level or hotter => checkpoint; also counts as a "serious event"
    upshift_after_s: float = 120.0
    critical_resume_after_s: float = 600.0
    preemptive_throttle_at: float | None = None  # Android headroom (1.0 = SEVERE throttling)
    preemptive_level: str | None = None
    replan_after_serious_events: int = 2
    max_hot_run_s: float | None = 60.0  # [PROPOSAL] cautious initial budget, grown by calibration; None = off
    hot_cool_break_s: float = DEFAULT_COOL_BREAK_S  # = Gate 2 min_cool_break_min
    target_hot_run_s: float | None = 300.0  # [PROPOSAL] 0.5 × X: calibration aims below the gate; None = fixed
    min_hot_budget_s: float = 60.0  # floor: never thrash below one minute of hot compute
    cautious_first_run_s: float | None = 300.0  # [PROPOSAL] (sweep 300..1200 s) warm-level compute seconds per uncalibrated night
    battery_guard_c: float | None = None  # Z-aware: at this battery temperature compute at the hot level's duty
    battery_stop_margin_c: float = 0.5  # ... and pause (checkpoint) this much above it (Android BatteryManager temp)
    dip_guard: bool = True  # keep the hot duty through a cool dip whose re-heat would push the run past the budget

    def __post_init__(self) -> None:
        if self.max_hot_run_s is not None and not self.max_hot_run_s > 0:
            raise ValueError("max_hot_run_s must be > 0 or None")
        if not self.hot_cool_break_s >= 0:
            raise ValueError("hot_cool_break_s must be >= 0")
        if self.max_hot_run_s is not None and self.critical_resume_after_s < self.hot_cool_break_s:
            raise ValueError("critical_resume_after_s must be >= hot_cool_break_s (resuming inside a run extends it)")
        if self.cautious_first_run_s is not None and not (math.isfinite(self.cautious_first_run_s)
                                                          and self.cautious_first_run_s >= 0):  # fmt: skip
            raise ValueError("cautious_first_run_s must be finite >= 0 or None")
        if not (math.isfinite(self.battery_stop_margin_c) and self.battery_stop_margin_c > 0):
            raise ValueError("battery_stop_margin_c must be finite > 0")
        if self.battery_guard_c is not None and not math.isfinite(self.battery_guard_c):
            raise ValueError("battery_guard_c must be finite or None")
        if self.target_hot_run_s is not None and not self.target_hot_run_s >= self.min_hot_budget_s > 0:
            raise ValueError("need target_hot_run_s >= min_hot_budget_s > 0")

    def is_hot(self, state: str) -> bool:
        return self.level(state) >= self.level(self.save_from)

    def level(self, state: str) -> int:
        return self.levels.index(state) if state in self.levels else len(self.levels) - 1

    def duty_of(self, state: str) -> float:
        return self.duty.get(state, 0.0)


IOS = GovernorConfig(
    levels=("nominal", "fair", "serious", "critical"),
    duty=MappingProxyType({"nominal": 1.0, "fair": 0.75, "serious": 0.30, "critical": 0.0}),
    save_from="serious",
)
ANDROID = GovernorConfig(
    levels=("none", "light", "moderate", "severe", "critical", "emergency", "shutdown"),
    duty=MappingProxyType(
        {"none": 1.0, "light": 1.0, "moderate": 0.7, "severe": 0.3, "critical": 0.0, "emergency": 0.0, "shutdown": 0.0}
    ),  # fmt: skip
    save_from="severe",
    preemptive_throttle_at=0.9,
    preemptive_level="moderate",
    battery_guard_c=40.5,  # [PROPOSAL] Z (42 °C) − 1.5 °C; sweep 40.5/41.0 × margin 0.3/0.5/0.75 (ADR-0014 add. 3)
)


@dataclass(frozen=True)
class GovernorState:
    state: str  # the level the governor currently acts on (may lag a cooler report)
    since_s: float
    paused: bool = False
    cool_since_s: float | None = None
    serious_events: int = 0
    cooling_since_s: float | None = None  # first of the current run of cooler-than-held readings
    cooling_level: str | None = None  # the last cooler-than-held reading: a hotter one restarts the hysteresis timer
    hot: HotRun = HotRun()  # online hot-run tracker (ADR-0014)
    budget_s: float | None = None  # current hot-run budget; None = the configured initial one
    budget_paused_at_s: float | None = None  # when the last budget pause began (overshoot not yet measured)
    calibrated: bool = False  # a run has been measured THIS night (a carried budget does not count: review H1)
    warm_used_s: float = 0.0  # seconds spent at the warm level on this uncalibrated night (cautious first run)
    last_obs_s: float | None = None
    battery_paused: bool = False  # Z guard: paused above guard + margin until held below the guard (review H3)
    battery_cool_since_s: float | None = None
    budget_pause: bool = False  # the current pause is a hot-run-budget pause (resumes when the run has ended)

    def budget(self, cfg: GovernorConfig) -> float | None:
        return self.budget_s if self.budget_s is not None else cfg.max_hot_run_s

    @staticmethod
    def start(cfg: GovernorConfig, reported: str, now: float, carried_budget_s: float | None = None) -> GovernorState:
        """`carried_budget_s`: the calibrated budget of the previous night on this device (clamped to the configured
        floor..target), so a night does not relearn 60 -> 120 -> 240 from scratch."""
        carried = None
        if carried_budget_s is not None and cfg.max_hot_run_s is not None and cfg.target_hot_run_s is not None:
            if not math.isfinite(carried_budget_s):
                raise ValueError("carried_budget_s must be finite")
            carried = min(cfg.target_hot_run_s, max(cfg.min_hot_budget_s, carried_budget_s))
        # a carried budget is a starting point, not a measurement of tonight: the cautious first run still applies
        return GovernorState(state=reported, since_s=now, paused=cfg.duty_of(reported) == 0.0, budget_s=carried)


@dataclass(frozen=True)
class Directive:
    duty: float  # fraction of wall time spent computing; 0 => paused
    save_checkpoint: bool = False
    replan: bool = False


def _hold_s(cfg: GovernorConfig, gs: GovernorState, now: float) -> float:
    """Hysteresis hold. Dip guard (ADR-0014): if a re-heat now would already make the gate's run (cool dips shorter
    than the break are merged) reach the budget, stay at the hot level's duty until the run has ended by the gate's
    rule — compute at full duty in the dip is what re-heats the device and stretches the run."""
    budget = gs.budget(cfg)
    hr = gs.hot
    if not (cfg.dip_guard and budget is not None and cfg.is_hot(gs.state) and hr.run_start_s is not None):
        return cfg.upshift_after_s
    if now - hr.run_start_s >= budget:
        return max(cfg.upshift_after_s, cfg.hot_cool_break_s)
    return cfg.upshift_after_s


def _held_state(cfg: GovernorConfig, gs: GovernorState, reported: str, now: float) -> GovernorState:
    if reported == gs.state:
        return replace(gs, cooling_since_s=None, cooling_level=None)
    hotter = cfg.level(reported) > cfg.level(gs.state)
    if not hotter:
        rewarmed = gs.cooling_level is not None and cfg.level(reported) > cfg.level(gs.cooling_level)
        since = now if gs.cooling_since_s is None or rewarmed else gs.cooling_since_s
        if now - since < _hold_s(cfg, gs, now):  # hysteresis: keep the hotter level until cooling is stable
            return replace(gs, cooling_since_s=since, cooling_level=reported)
    return replace(gs, state=reported, since_s=now, cooling_since_s=None, cooling_level=None)


def _pause_update(cfg: GovernorConfig, gs: GovernorState, reported: str, now: float) -> GovernorState:
    if not gs.paused:
        return gs
    if gs.budget_pause and cfg.duty_of(reported) == 0.0:
        gs = replace(gs, budget_pause=False, cool_since_s=None)  # critical inside a budget pause: the critical rule owns it
    if gs.budget_pause:
        # a budget pause ends when the gate would call the run over: below the hot level for the cool break
        # (review: waiting for the coolest level stranded warm devices for the rest of the night)
        still_hot, wait = cfg.is_hot(reported), max(cfg.hot_cool_break_s, cfg.upshift_after_s)
    else:
        still_hot, wait = cfg.level(reported) > 0, cfg.critical_resume_after_s
    if still_hot:
        return replace(gs, cool_since_s=None)
    cool_since = gs.cool_since_s if gs.cool_since_s is not None else now
    if now - cool_since >= wait:
        return replace(gs, paused=False, cool_since_s=None, budget_pause=False, state=reported, since_s=now,
                       cooling_since_s=None, cooling_level=None)  # fmt: skip
    return replace(gs, cool_since_s=cool_since)


def _calibrate(cfg: GovernorConfig, gs: GovernorState, now: float) -> GovernorState:
    """After a budget pause, once the run has ended by the gate's rule: budget += target − measured run length."""
    hr = gs.hot
    if gs.budget_paused_at_s is None or hr.cool_since_s is None or hr.run_start_s is None:
        return gs
    if now - hr.cool_since_s < cfg.hot_cool_break_s:
        return gs  # a re-heat now would still extend the same run
    if cfg.target_hot_run_s is None:
        return replace(gs, budget_paused_at_s=None)
    run = hr.cool_since_s - hr.run_start_s
    cur = gs.budget(cfg) or cfg.target_hot_run_s
    # multiplicative: the run is budget + inertia, and a longer budget heats the device further, so inertia grows with
    # the budget. Scaling by target / R is exact if R ∝ budget and conservative if inertia is fixed; additive
    # error feedback oscillated in simulation. Growth is capped at ×2 per run.
    nxt = min(cur * cfg.target_hot_run_s / max(run, 1.0), 2 * cur)
    return replace(gs, budget_s=min(cfg.target_hot_run_s, max(cfg.min_hot_budget_s, nxt)), budget_paused_at_s=None,
                   calibrated=True)  # fmt: skip


def _cautious(cfg: GovernorConfig, gs: GovernorState) -> bool:
    """Cautious first run: on an uncalibrated night, the first `cautious_first_run_s` seconds spent at the level just
    below hot (cumulative, review M3: an early blip spends only its own seconds) compute at the hot level's duty. A
    fast heater with large inertia overshoots far past the budget on its first crossing (sim: 13 min at 3 °C/min,
    τ 120); a device oscillating below hot spends the window once instead of being throttled all night."""
    lim = cfg.cautious_first_run_s
    if lim is None or cfg.max_hot_run_s is None or gs.calibrated:
        return False
    return cfg.level(gs.state) == cfg.level(cfg.save_from) - 1 and gs.warm_used_s < lim


def _battery_update(cfg: GovernorConfig, gs: GovernorState, temp: float | None, now: float) -> GovernorState:
    """Z guard state machine: pause (with checkpoint) at guard + margin; resume only after `upshift_after_s` below the
    guard. A non-finite reading is unknown and counts as hot: throttled to the hot duty, never paused by itself (the
    OS thermal state still pauses at critical). No reading at all leaves the state as is, so a sensor that disappears
    during a battery pause keeps the night paused: safe, and the night ends `not_completed` rather than guessing."""
    g = cfg.battery_guard_c
    if g is None or temp is None:
        return gs
    hot = not math.isfinite(temp) or temp >= g
    if math.isfinite(temp) and temp >= g + cfg.battery_stop_margin_c:
        return replace(gs, battery_paused=True, battery_cool_since_s=None)
    if not gs.battery_paused:
        return gs
    if hot:
        return replace(gs, battery_cool_since_s=None)
    since = gs.battery_cool_since_s if gs.battery_cool_since_s is not None else now
    if now - since >= cfg.upshift_after_s:
        return replace(gs, battery_paused=False, battery_cool_since_s=None)
    return replace(gs, battery_cool_since_s=since)


def _battery_cap(cfg: GovernorConfig, gs: GovernorState, temp: float | None) -> float:
    if gs.battery_paused:
        return 0.0
    g = cfg.battery_guard_c
    if g is None or temp is None:
        return 1.0
    return cfg.duty_of(cfg.save_from) if (not math.isfinite(temp) or temp >= g) else 1.0


def _warm_update(cfg: GovernorConfig, gs: GovernorState, prev: GovernorState, now: float) -> GovernorState:
    """Accumulate seconds of COMPUTE at the warm level since the previous reading: not the hysteresis hold after a
    cooler report (re-review M-a), not a pause of any kind (M-b)."""
    warm = cfg.level(cfg.save_from) - 1
    dt = 0.0 if prev.last_obs_s is None else max(0.0, now - prev.last_obs_s)
    computing = cfg.level(prev.state) == warm and prev.cooling_since_s is None and not prev.paused \
        and not prev.battery_paused  # fmt: skip
    used = gs.warm_used_s + (dt if computing else 0.0)
    return replace(gs, warm_used_s=used, last_obs_s=now)


def observe(
    cfg: GovernorConfig, gs: GovernorState, reported: str, headroom: float | None, now: float,
    battery_temp_c: float | None = None,
) -> tuple[GovernorState, Directive]:
    prev_level = cfg.level(gs.state)
    gs = _calibrate(cfg, gs, now)  # measure a finished run BEFORE this reading can start the next one (sparse readings)
    new = _held_state(cfg, gs, reported, now) if not gs.paused else gs
    new = replace(new, hot=gs.hot.update(cfg.is_hot(reported), now, cfg.hot_cool_break_s))
    if new.hot.run_start_s is not None and new.hot.run_start_s != gs.hot.run_start_s:
        # one serious event per hot run by the gate's rule (review M4: the held state hides re-entries)
        new = replace(new, serious_events=new.serious_events + 1)
    budget = new.budget(cfg)
    over_budget = budget is not None and new.hot.run_s(now) >= budget  # a re-heat inside a dip keeps the run's start
    if not gs.paused and (cfg.duty_of(new.state) == 0.0 or over_budget):
        by_budget = over_budget and cfg.duty_of(new.state) > 0.0
        in_run = new.hot.run_start_s is not None and new.hot.cool_since_s is None
        # a CRITICAL pause inside a hot run is measured too: a long run must shrink the budget, not be forgotten
        measure = cfg.max_hot_run_s is not None and (over_budget or in_run)
        new = replace(new, paused=True, cool_since_s=None, budget_pause=by_budget,
                      budget_paused_at_s=now if measure else None)  # fmt: skip
    new = _pause_update(cfg, new, reported, now)
    duty = 0.0 if new.paused else cfg.duty_of(new.state)
    duty = min(duty, cfg.duty_of(reported))  # never above what the current report allows
    new = _warm_update(cfg, new, gs, now)
    new = _battery_update(cfg, new, battery_temp_c, now)
    duty = min(duty, _battery_cap(cfg, new, battery_temp_c))  # Gate 2 Z (battery temperature) is a hard line too
    if _cautious(cfg, new):
        duty = min(duty, cfg.duty_of(cfg.save_from))
    # None = this device has no headroom API (profile says so): no penalty. NaN = the API exists but cannot say
    # (getThermalHeadroom returns NaN when throttled or unsupported): unknown is treated as hot, like the battery
    if cfg.preemptive_throttle_at is not None and cfg.preemptive_level and headroom is not None \
            and (math.isnan(headroom) or headroom > cfg.preemptive_throttle_at):  # fmt: skip
        duty = min(duty, cfg.duty_of(cfg.preemptive_level))
    became_hot = cfg.level(new.state) >= cfg.level(cfg.save_from) and cfg.level(new.state) > prev_level
    save = (new.paused and not gs.paused) or became_hot or (new.battery_paused and not gs.battery_paused)
    return new, Directive(duty, save, new.serious_events >= cfg.replan_after_serious_events)


def pause_after_step(step_s: float, duty: float) -> float:
    """Sleep after a step of `step_s` seconds so that compute / wall time == duty."""
    if not 0 < duty <= 1:
        raise ValueError("duty must be in (0, 1]")
    return step_s * (1 / duty - 1)
