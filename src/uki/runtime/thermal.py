"""Thermal governor (8.7, Appendix F.1) as a pure function: (config, state, OS report, headroom, now) -> directive.

Heating downshifts immediately; cooling upshifts only after the cooler reading has held for `upshift_after_s`
(hysteresis timed from when cooling started, reset by any hotter reading). Duty 0 => save a
checkpoint and pause until the coolest state has held for `critical_resume_after_s`. Unknown OS states count as hottest.
State names and levels: iOS ProcessInfo.ThermalState, Android PowerManager.THERMAL_STATUS_* (SOURCES S-17, S-18).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType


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
    duty=MappingProxyType({"none": 1.0, "light": 1.0, "moderate": 0.7, "severe": 0.3, "critical": 0.0,
                           "emergency": 0.0, "shutdown": 0.0}),  # fmt: skip
    save_from="severe",
    preemptive_throttle_at=0.9,
    preemptive_level="moderate",
)


@dataclass(frozen=True)
class GovernorState:
    state: str  # the level the governor currently acts on (may lag a cooler report)
    since_s: float
    paused: bool = False
    cool_since_s: float | None = None
    serious_events: int = 0
    cooling_since_s: float | None = None  # first of the current run of cooler-than-held readings

    @staticmethod
    def start(cfg: GovernorConfig, reported: str, now: float) -> GovernorState:
        return GovernorState(state=reported, since_s=now, paused=cfg.duty_of(reported) == 0.0)


@dataclass(frozen=True)
class Directive:
    duty: float  # fraction of wall time spent computing; 0 => paused
    save_checkpoint: bool = False
    replan: bool = False


def _held_state(cfg: GovernorConfig, gs: GovernorState, reported: str, now: float) -> GovernorState:
    if reported == gs.state:
        return replace(gs, cooling_since_s=None)
    hotter = cfg.level(reported) > cfg.level(gs.state)
    if not hotter:
        since = gs.cooling_since_s if gs.cooling_since_s is not None else now
        if now - since < cfg.upshift_after_s:
            return replace(gs, cooling_since_s=since)  # hysteresis: keep the hotter level until cooling is stable
    entering_serious = hotter and cfg.level(reported) >= cfg.level(cfg.save_from) > cfg.level(gs.state)
    return replace(gs, state=reported, since_s=now, cooling_since_s=None,
                   serious_events=gs.serious_events + int(entering_serious))  # fmt: skip


def _pause_update(cfg: GovernorConfig, gs: GovernorState, reported: str, now: float) -> GovernorState:
    if not gs.paused:
        return gs
    if cfg.level(reported) > 0:
        return replace(gs, cool_since_s=None)
    cool_since = gs.cool_since_s if gs.cool_since_s is not None else now
    if now - cool_since >= cfg.critical_resume_after_s:
        return replace(gs, paused=False, cool_since_s=None, state=reported, since_s=now)
    return replace(gs, cool_since_s=cool_since)


def observe(
    cfg: GovernorConfig, gs: GovernorState, reported: str, headroom: float | None, now: float
) -> tuple[GovernorState, Directive]:
    prev_level = cfg.level(gs.state)
    new = _held_state(cfg, gs, reported, now) if not gs.paused else gs
    if not gs.paused and cfg.duty_of(new.state) == 0.0:
        new = replace(new, paused=True, cool_since_s=None)
    new = _pause_update(cfg, new, reported, now)
    duty = 0.0 if new.paused else cfg.duty_of(new.state)
    duty = min(duty, cfg.duty_of(reported))  # never above what the current report allows
    if cfg.preemptive_throttle_at is not None and cfg.preemptive_level and headroom is not None \
            and headroom > cfg.preemptive_throttle_at:  # fmt: skip
        duty = min(duty, cfg.duty_of(cfg.preemptive_level))
    became_hot = cfg.level(new.state) >= cfg.level(cfg.save_from) and cfg.level(new.state) > prev_level
    save = (new.paused and not gs.paused) or became_hot
    return new, Directive(duty, save, new.serious_events >= cfg.replan_after_serious_events)


def pause_after_step(step_s: float, duty: float) -> float:
    """Sleep after a step of `step_s` seconds so that compute / wall time == duty."""
    if not 0 < duty <= 1:
        raise ValueError("duty must be in (0, 1]")
    return step_s * (1 / duty - 1)
