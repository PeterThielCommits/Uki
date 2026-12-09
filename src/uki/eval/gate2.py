"""Gate 2 analyzer (9.2, 9.4): measured night logs -> per-device and gate verdicts under fixed criteria.

Rules that make the gate impossible to game:
- criteria are read from configs/gate2_criteria.yaml; while `status != fixed` (ADR-0013 not signed off) the analyzer
  never outputs PASS — at most PROVISIONAL;
- synthetic logs (meta.synthetic = true) are ignored unless a test explicitly allows them;
- a target device with no (or fewer than min_nights) measured nights FAILS;
- min / median / max night duration are always reported.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid

HOT = {"ios": frozenset({"serious", "critical"}),
       "android": frozenset({"severe", "critical", "emergency", "shutdown"})}  # fmt: skip
WINDOW_MIN = 30.0  # throughput windows at start / end of the night
_FIXED_REASONS = frozenset({"duration", "not_completed", "nights<3", "not_measured"})  # independent of X/Y/Z
Verdict = Literal["PASS", "FAIL", "PROVISIONAL"]


@dataclass(frozen=True)
class Criteria:
    max_night_min: float
    max_consecutive_hot_min: float
    max_throughput_drop: float
    max_battery_temp_c: float
    min_nights: int
    status: Literal["proposal", "fixed"]
    target_devices: tuple[str, ...]


@dataclass(frozen=True)
class NightResult:
    device_id: str
    duration_min: float
    max_consecutive_hot_min: float
    throughput_drop: float
    peak_battery_temp_c: float | None
    minutes_by_state: Mapping[str, float]
    failures: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class DeviceVerdict:
    verdict: Verdict
    reasons: tuple[str, ...]
    nights: int
    duration_min: tuple[float, float, float] | None  # min, median, max


@dataclass(frozen=True)
class GateVerdict:
    verdict: Verdict
    devices: Mapping[str, DeviceVerdict] = field(default_factory=dict)


def load_criteria(path: Path) -> Criteria:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    keys = set(Criteria.__dataclass_fields__)
    if not isinstance(raw, dict) or set(raw) != keys or raw["status"] not in ("proposal", "fixed"):
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1})
    return Criteria(**{**raw, "target_devices": tuple(raw["target_devices"])})


def load_night(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not is_valid("soak_night.v1", obj):
        raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1})
    return dict(obj)


def _hot_run_min(samples: Sequence[Mapping[str, Any]], hot: frozenset[str]) -> float:
    best = run = 0.0
    for prev, cur in zip(samples, samples[1:], strict=False):
        dt = (cur["t_s"] - prev["t_s"]) / 60
        run = run + dt if prev["thermal_state"] in hot else 0.0
        best = max(best, run)
    if samples and samples[-1]["thermal_state"] in hot:  # the last sample covers one cadence interval
        gap = (samples[-1]["t_s"] - samples[-2]["t_s"]) / 60 if len(samples) > 1 else 0.5
        best = max(best, run + gap)
    return best


def _drop(samples: Sequence[Mapping[str, Any]]) -> float:
    if not samples:
        return 0.0
    end = samples[-1]["t_s"]
    first = [s["tokens_per_s"] for s in samples if s["t_s"] < WINDOW_MIN * 60]
    last = [s["tokens_per_s"] for s in samples if s["t_s"] > end - WINDOW_MIN * 60]
    start = statistics.fmean(first) if first else 0.0
    return 0.0 if start <= 0 else max(0.0, 1 - statistics.fmean(last) / start)


def analyze_night(night: Mapping[str, Any], c: Criteria) -> NightResult:
    meta, samples, out = night["meta"], sorted(night["samples"], key=lambda s: s["t_s"]), night["outcome"]
    duration = max(float(out["duration_min"]), samples[-1]["t_s"] / 60 if samples else 0.0)
    hot_run = _hot_run_min(samples, HOT[meta["os"]])
    drop = _drop(samples)
    temps = [s["battery_temp_c"] for s in samples if s.get("battery_temp_c") is not None]
    by_state: dict[str, float] = {}
    gaps = [(b["t_s"] - a["t_s"]) / 60 for a, b in zip(samples, samples[1:], strict=False)]
    cadence = statistics.median(gaps) if gaps else 0.5
    for s, dt in zip(samples, [*gaps, cadence], strict=True):
        by_state[s["thermal_state"]] = by_state.get(s["thermal_state"], 0.0) + dt
    checks = (("not_completed", not out["completed"]), ("duration", duration > c.max_night_min),
              ("overheat_consecutive", hot_run > c.max_consecutive_hot_min),
              ("throughput_drop", drop > c.max_throughput_drop),
              ("battery_temp", bool(temps) and max(temps) > c.max_battery_temp_c))  # fmt: skip
    return NightResult(meta["device_id"], duration, hot_run, drop, max(temps) if temps else None, by_state,
                       tuple(name for name, bad in checks if bad))  # fmt: skip


def _device(results: Sequence[NightResult], c: Criteria) -> DeviceVerdict:
    if not results:
        return DeviceVerdict("FAIL", ("not_measured",), 0, None)
    d = sorted(r.duration_min for r in results)
    span = (d[0], statistics.median(d), d[-1])
    reasons = sorted({f for r in results for f in r.failures})
    if len(results) < c.min_nights:
        reasons.append("nights<3")
    if not reasons:
        return DeviceVerdict("PASS" if c.status == "fixed" else "PROVISIONAL", (), len(results), span)
    if c.status != "fixed" and not set(reasons) <= _FIXED_REASONS:
        return DeviceVerdict("PROVISIONAL", tuple(reasons), len(results), span)
    return DeviceVerdict("FAIL", tuple(reasons), len(results), span)


def gate_verdict(nights: Iterable[Mapping[str, Any]], c: Criteria, allow_synthetic: bool = False) -> GateVerdict:
    usable = [n for n in nights if allow_synthetic or not n["meta"]["synthetic"]]
    by_dev: dict[str, list[NightResult]] = {d: [] for d in c.target_devices}
    for n in usable:
        if n["meta"]["device_id"] in by_dev:
            by_dev[n["meta"]["device_id"]].append(analyze_night(n, c))
    devices = {d: _device(r, c) for d, r in by_dev.items()}
    verdicts = {v.verdict for v in devices.values()}
    gate: Verdict = "FAIL" if "FAIL" in verdicts or not devices else ("PROVISIONAL" if "PROVISIONAL" in verdicts else "PASS")
    return GateVerdict(gate, devices)


def render_md(v: GateVerdict, c: Criteria) -> str:
    rows = ["| device | nights | night min / median / max (min) | verdict | reasons |", "|---|---|---|---|---|"]
    for d, r in v.devices.items():
        span = "—" if r.duration_min is None else " / ".join(f"{x:.0f}" for x in r.duration_min)
        rows.append(f"| {d} | {r.nights} | {span} | {r.verdict} | {', '.join(r.reasons) or '—'} |")
    head = f"Gate 2 verdict: **{v.verdict}** (criteria status: {c.status}; ≤ {c.max_night_min:.0f} min, ≥ {c.min_nights} nights)"
    return head + "\n\n" + "\n".join(rows)
