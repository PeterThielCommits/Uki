"""[SIMULATION] first-order (RC) thermal model of a phone under the governor (C29).

dT/dt = heat_full * duty − (T − T_ambient) / tau. The OS thermal state is a threshold function of T.
All parameters are illustrative [ASSUMPTION]; this explores governor behaviour and sensitivity, it says NOTHING
about real devices and can never be evidence for Gate 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from uki.runtime.hotrun import longest_hot_run_s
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


def simulate_night(cfg: GovernorConfig, m: ThermalModel, minutes: float, tps: float,
                   governed: bool = True) -> SimResult:  # fmt: skip
    temp, now, tokens, duty_sum = m.start_c, 0.0, 0.0, 0.0
    gs = GovernorState.start(cfg, m.state(temp), 0.0)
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
    return SimResult(tokens, peak, by_state, gs.serious_events, duty_sum / max(steps, 1), hot_min)


def required_tps(tokens: int, train_min: float, duty: float) -> float:
    """Sustained training tokens/s a device must deliver to reach `tokens` in the train budget at mean `duty`."""
    if train_min <= 0 or not 0 < duty <= 1:
        raise ValueError("train_min > 0 and duty in (0, 1]")
    return tokens / (train_min * 60 * duty)
