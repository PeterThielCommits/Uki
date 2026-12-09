"""[SIMULATION] first-order (RC) thermal model of a phone under the governor (C29).

dT/dt = heat_full * duty − (T − T_ambient) / tau. The OS thermal state is a threshold function of T.
All parameters are illustrative [ASSUMPTION]; this explores governor behaviour and sensitivity, it says NOTHING
about real devices and can never be evidence for Gate 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from uki.runtime.hotrun import longest_hot_run_s
from uki.runtime.soaklog import SoakRecorder
from uki.runtime.thermal import GovernorConfig, GovernorState, observe

DT_S = 30.0  # log cadence of the measurement protocol (9.2)


@dataclass(frozen=True)
class ThermalModel:
    ambient_c: float = 25.0
    start_c: float = 30.0
    tau_min: float = 30.0
    heat_c_per_min_full: float = 0.8
    thresholds_c: tuple[float, ...] = (38.0, 42.0, 46.0)  # boundaries between consecutive states
    states: tuple[str, ...] = ("nominal", "fair", "serious", "critical")

    def __post_init__(self) -> None:
        if self.tau_min <= 0 or self.heat_c_per_min_full < 0:
            raise ValueError("tau must be > 0, heat >= 0")
        if list(self.thresholds_c) != sorted(self.thresholds_c) or len(self.thresholds_c) != len(self.states) - 1:
            raise ValueError("thresholds must be ascending, one fewer than states")

    def state(self, temp_c: float) -> str:
        return self.states[sum(temp_c >= t for t in self.thresholds_c)]


@dataclass(frozen=True)
class SimResult:
    tokens: float
    max_temp_c: float
    minutes_by_state: dict[str, float] = field(default_factory=dict)
    throttle_events: int = 0
    mean_duty: float = 0.0
    max_hot_run_min: float = 0.0  # Gate 2 rule (ADR-0014) over the reported states
    final_budget_s: float | None = None  # budget the governor holds at the end, to carry (None: none held)


def simulate_night(cfg: GovernorConfig, m: ThermalModel, minutes: float, tps: float, governed: bool = True,
                   carried_budget_s: float | None = None) -> SimResult:  # fmt: skip
    temp, now, tokens, duty_sum = m.start_c, 0.0, 0.0, 0.0
    gs = GovernorState.start(cfg, m.state(temp), 0.0, carried_budget_s)
    by_state: dict[str, float] = {}
    hot_iv: list[tuple[float, float, bool]] = []
    peak, steps = temp, int(minutes * 60 / DT_S)
    for _ in range(steps):
        reported = m.state(temp)
        gs, d = observe(cfg, gs, reported, None, now)
        duty = d.duty if governed else 1.0
        tokens += tps * duty * DT_S
        duty_sum += duty
        temp += (m.heat_c_per_min_full * duty - (temp - m.ambient_c) / m.tau_min) * DT_S / 60
        by_state[reported] = by_state.get(reported, 0.0) + DT_S / 60
        hot_iv.append((now, now + DT_S, cfg.is_hot(reported)))
        peak, now = max(peak, temp), now + DT_S
    hot_min = longest_hot_run_s(hot_iv, cfg.hot_cool_break_s) / 60
    return SimResult(tokens, peak, by_state, gs.serious_events, duty_sum / max(steps, 1), hot_min, gs.budget_s)


def required_tps(tokens: int, train_min: float, duty: float) -> float:
    """Sustained training tokens/s a device must deliver to reach `tokens` in the train budget at mean `duty`."""
    if train_min <= 0 or not 0 < duty <= 1:
        raise ValueError("train_min > 0 and duty in (0, 1]")
    return tokens / (train_min * 60 * duty)


ANDROID_MODEL = ThermalModel(
    thresholds_c=(36.0, 39.0, 42.0, 46.0), states=("none", "light", "moderate", "severe", "critical")
)


def _headroom(m: ThermalModel, temp: float) -> float:
    """[ASSUMPTION] Android thermal headroom: linear from ambient (0) to the SEVERE threshold (1.0), as the
    getThermalHeadroom forecast would read; 1.0 = SEVERE throttling."""
    severe = m.thresholds_c[2]
    return round(max(0.0, min(2.0, (temp - m.ambient_c) / max(severe - m.ambient_c, 1e-6))), 4)


def simulate_soak(cfg: GovernorConfig, m: ThermalModel, *, device_id: str, os_name: str, night_index: int,
                  planned_tokens: int, tps: float, key_id: str, key: bytes, **opts: Any) -> dict[str, Any]:  # fmt: skip
    """[SIMULATION] one soak night as a signed soak_night.v1 log; options as in `simulate_soak_carry`."""
    return simulate_soak_carry(cfg, m, device_id=device_id, os_name=os_name, night_index=night_index,
                               planned_tokens=planned_tokens, tps=tps, key_id=key_id, key=key, **opts)[0]  # fmt: skip


def simulate_soak_carry(cfg: GovernorConfig, m: ThermalModel, *, device_id: str, os_name: str, night_index: int,
                        planned_tokens: int, tps: float, key_id: str, key: bytes, max_minutes: float = 360.0,
                        rss_mb: float = 2000.0, campaign_id: str = "sim-campaign",
                        started_at: str = "2026-01-01T22:00:00Z",
                        carried_budget_s: float | None = None) -> tuple[dict[str, Any], float | None]:  # fmt: skip
    """[SIMULATION] one soak night as a signed soak_night.v1 log (synthetic=True): runs until the planned workload is
    trained or the window ends; a night done within one step gets an idle closing sample (duty 0), because a log needs
    two samples and the analyzer reads the last one as one cadence. Battery temperature = model temperature on Android [ASSUMPTION]; iOS exposes none.
    Returns the log and the budget the governor holds at the end (clamped carry or calibrated; None = none) for the
    next night."""
    meta = {"protocol": "9.2-v1", "device_id": device_id, "os": os_name, "os_version": "sim", "night_index": night_index,
            "model_step": "sim", "campaign_id": campaign_id, "started_at": started_at,
            "ambient_c": m.ambient_c, "synthetic": True, "planned_tokens": planned_tokens}  # fmt: skip
    rec = SoakRecorder.start(meta, key_id=key_id, key=key)
    temp, now, tokens = m.start_c, 0.0, 0.0
    gs = GovernorState.start(cfg, m.state(temp), 0.0, carried_budget_s)
    while (tokens < planned_tokens or len(rec.samples) < 2) and now + DT_S <= max_minutes * 60:
        reported = m.state(temp)
        head = _headroom(m, temp) if os_name == "android" else None
        batt = round(temp, 1) if os_name == "android" else None  # 0.1 °C steps [ASSUMPTION, S-24 VERIFY]
        gs, d = observe(cfg, gs, reported, head, now, batt)
        duty = d.duty if tokens < planned_tokens else 0.0  # done: idle closing interval
        rec = rec.add({"t_s": now, "tokens_per_s": tps * duty, "thermal_state": reported,
                       "battery_temp_c": batt, "battery_pct": 80.0,
                       "thermal_headroom": head,
                       "charging": True, "rss_mb": rss_mb, "duty": duty})  # fmt: skip
        tokens += tps * duty * DT_S
        temp += (m.heat_c_per_min_full * duty - (temp - m.ambient_c) / m.tau_min) * DT_S / 60
        now += DT_S
    done = tokens >= planned_tokens
    log = rec.finish({"completed": done, "duration_min": now / 60, "tokens_trained": int(tokens),
                      "abort_reason": None if done else "E_WINDOW_EXHAUSTED"})  # fmt: skip
    return log, gs.budget_s
