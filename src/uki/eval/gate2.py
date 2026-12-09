"""Gate 2 analyzer (9.2, 9.4): measured night logs -> per-device and gate verdicts under fixed criteria.

Rules that make the gate impossible to game:
- criteria are read from configs/gate2_criteria.yaml and type-checked; while `status != fixed` (ADR-0013 not signed
  off) the analyzer never outputs PASS — at most PROVISIONAL;
- synthetic logs (meta.synthetic = true) are ignored unless a test explicitly allows them;
- a target device with no (or fewer than min_nights distinct) measured nights FAILS;
- the night length is measured from the samples, never only taken from the self-reported outcome;
- a log that cannot support a verdict (non-finite numbers, wrong thermal words for its OS, gaps, too short, duplicated,
  Android without battery temperature) FAILS: missing evidence is never read as "no overheat";
- min / median / max night duration are always reported.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_serializer, field_validator

from uki.core.errors import ErrorCode, UkiError
from uki.core.frozen import FrozenMap
from uki.core.schema import is_valid

OsName = Literal["ios", "android"]
STATES: Mapping[str, frozenset[str]] = FrozenMap({
    "ios": frozenset({"nominal", "fair", "serious", "critical"}),  # ProcessInfo.ThermalState
    "android": frozenset({"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"}),  # THERMAL_STATUS_*
})  # fmt: skip
HOT: Mapping[str, frozenset[str]] = FrozenMap({
    "ios": frozenset({"serious", "critical"}),
    "android": frozenset({"severe", "critical", "emergency", "shutdown"}),
})  # fmt: skip
SAMPLE_S = 30.0  # protocol 9.2 cadence
MAX_GAP_S = 4 * SAMPLE_S  # a longer hole in the log means the night is not observed
WINDOW_MIN = 30.0  # throughput windows at start / end of the night (shrunk to a third of short nights)
# reasons that do not depend on the [PROPOSAL] thresholds X / Y / Z: they FAIL even while criteria are a proposal
_FIXED_REASONS = frozenset({
    "duration", "not_completed", "too_few_nights", "not_measured", "log_incomplete", "sampling_gap",
    "thermal_state_os_mismatch", "os_mismatch", "duplicate_night", "battery_temp_missing", "throughput_unmeasurable",
})  # fmt: skip
Verdict = Literal["PASS", "FAIL", "PROVISIONAL"]


class Criteria(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    status: Literal["proposal", "fixed"]
    max_night_min: float = Field(gt=0, le=1440, allow_inf_nan=False)
    min_nights: int = Field(ge=1, le=100)
    max_consecutive_hot_min: float = Field(ge=0, le=1440, allow_inf_nan=False)  # X
    min_cool_break_min: float = Field(ge=0, le=1440, allow_inf_nan=False)  # a hot run ends only after this much real cooling
    max_throughput_drop: float = Field(ge=0, le=1, allow_inf_nan=False)  # Y
    max_battery_temp_c: float = Field(gt=0, le=100, allow_inf_nan=False)  # Z
    target_devices: Mapping[str, OsName] = Field(min_length=1)

    @field_validator("target_devices", mode="after")
    @classmethod
    def _ids(cls, v: Mapping[str, OsName]) -> Mapping[str, OsName]:
        if not all(isinstance(k, str) and 0 < len(k) <= 64 for k in v):
            raise ValueError("bad device id")
        return FrozenMap(v)

    @field_serializer("target_devices")
    def _dump(self, v: Mapping[str, OsName]) -> dict[str, OsName]:
        return dict(v)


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


def _invalid() -> NoReturn:
    raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1})


def load_criteria(path: Path) -> Criteria:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        _invalid()
    try:
        return Criteria.model_validate(raw)
    except ValidationError:
        _invalid()


def load_night(path: Path) -> dict[str, Any]:
    def reject(_: str) -> NoReturn:  # NaN / Infinity are not JSON numbers (RFC 8259)
        _invalid()

    obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
    if not is_valid("soak_night.v1", obj):
        _invalid()
    return dict(obj)


def _check_finite(night: Mapping[str, Any]) -> None:
    def walk(x: Any) -> None:
        if isinstance(x, float) and not math.isfinite(x):
            _invalid()
        if isinstance(x, Mapping):
            for v in x.values():
                walk(v)
        elif isinstance(x, list | tuple):
            for v in x:
                walk(v)

    walk(night)


def _intervals(samples: Sequence[Mapping[str, Any]]) -> list[tuple[float, float, str]]:
    """Each sample covers [t_i, t_{i+1}); the last one covers one median cadence."""
    ts = [float(s["t_s"]) for s in samples]
    gaps = [b - a for a, b in zip(ts, ts[1:], strict=False)]
    cadence = statistics.median(gaps) if gaps else SAMPLE_S
    ends = [*ts[1:], ts[-1] + cadence]
    return [(a, b, s["thermal_state"]) for a, b, s in zip(ts, ends, samples, strict=True)]


def _hot_run_min(iv: Sequence[tuple[float, float, str]], hot: frozenset[str], cool_break_s: float) -> float:
    """Longest wall-clock hot run; cool dips shorter than `cool_break_s` do not end it."""
    best, run_start, last_hot_end = 0.0, None, None
    for a, b, state in iv:
        if state not in hot:
            continue
        if run_start is None or last_hot_end is None or a - last_hot_end >= cool_break_s:
            run_start = a
        last_hot_end = b
        best = max(best, b - run_start)
    return best / 60


def _drop(samples: Sequence[Mapping[str, Any]]) -> float | None:
    """1 − mean(tok/s, last window) / mean(tok/s, first window); None if the start cannot be measured."""
    t0, end = float(samples[0]["t_s"]), float(samples[-1]["t_s"])
    w = min(WINDOW_MIN * 60, (end - t0) / 3)  # windows never overlap
    first = [s["tokens_per_s"] for s in samples if s["t_s"] < t0 + w] or [samples[0]["tokens_per_s"]]
    last = [s["tokens_per_s"] for s in samples if s["t_s"] > end - w] or [samples[-1]["tokens_per_s"]]
    start = statistics.fmean(first)
    return None if start <= 0 else max(0.0, 1 - statistics.fmean(last) / start)


def analyze_night(night: Mapping[str, Any], c: Criteria) -> NightResult:
    _check_finite(night)
    meta, out = night["meta"], night["outcome"]
    samples = sorted(night["samples"], key=lambda s: s["t_s"])
    os_name, reported = meta["os"], float(out["duration_min"])
    fails: list[str] = []
    if not out["completed"]:
        fails.append("not_completed")
    if meta["device_id"] in c.target_devices and c.target_devices[meta["device_id"]] != os_name:
        fails.append("os_mismatch")
    if len(samples) < 2:
        fails.append("log_incomplete")
        return NightResult(meta["device_id"], reported, 0.0, 0.0, None, {}, tuple(fails))
    span_s = float(samples[-1]["t_s"]) - float(samples[0]["t_s"])
    duration = max(reported, span_s / 60)
    if reported * 60 > span_s + MAX_GAP_S:
        fails.append("log_incomplete")
    if any(b["t_s"] - a["t_s"] > MAX_GAP_S for a, b in zip(samples, samples[1:], strict=False)):
        fails.append("sampling_gap")
    if any(s["thermal_state"] not in STATES[os_name] for s in samples):
        fails.append("thermal_state_os_mismatch")
    iv = _intervals(samples)
    by_state: dict[str, float] = {}
    for a, b, state in iv:
        by_state[state] = by_state.get(state, 0.0) + (b - a) / 60
    hot_run = _hot_run_min(iv, HOT[os_name], c.min_cool_break_min * 60)
    drop = _drop(samples)
    temps = [float(s["battery_temp_c"]) for s in samples if s.get("battery_temp_c") is not None]
    checks = (("duration", duration > c.max_night_min),
              ("overheat_consecutive", hot_run > c.max_consecutive_hot_min),
              ("throughput_unmeasurable", drop is None),
              ("throughput_drop", drop is not None and drop > c.max_throughput_drop),
              ("battery_temp_missing", os_name == "android" and not temps),
              ("battery_temp", bool(temps) and max(temps) > c.max_battery_temp_c))  # fmt: skip
    fails += [name for name, bad in checks if bad]
    return NightResult(meta["device_id"], duration, hot_run, drop or 0.0, max(temps) if temps else None, by_state,
                       tuple(fails))  # fmt: skip


def _fingerprint(night: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(night["samples"], sort_keys=True).encode()).hexdigest()


def _device(results: Sequence[NightResult], c: Criteria, extra: Iterable[str] = ()) -> DeviceVerdict:
    if not results:
        return DeviceVerdict("FAIL", ("not_measured",), 0, None)
    d = sorted(r.duration_min for r in results)
    span = (d[0], statistics.median(d), d[-1])
    reasons = sorted({f for r in results for f in r.failures} | set(extra))
    if len(results) < c.min_nights:
        reasons.append("too_few_nights")
    if not reasons:
        return DeviceVerdict("PASS" if c.status == "fixed" else "PROVISIONAL", (), len(results), span)
    if c.status != "fixed" and not set(reasons) <= _FIXED_REASONS:
        return DeviceVerdict("PROVISIONAL", tuple(reasons), len(results), span)
    return DeviceVerdict("FAIL", tuple(reasons), len(results), span)


def gate_verdict(nights: Iterable[Mapping[str, Any]], c: Criteria, allow_synthetic: bool = False) -> GateVerdict:
    """Each (device, night_index) and each distinct sample log counts once; a repeat marks the device duplicate_night."""
    usable = [n for n in nights if allow_synthetic or not n["meta"]["synthetic"]]
    by_dev: dict[str, list[NightResult]] = {d: [] for d in c.target_devices}
    dup: set[str] = set()
    seen_idx: set[tuple[str, int]] = set()
    seen_log: set[str] = set()
    for n in usable:
        dev = n["meta"]["device_id"]
        if dev not in by_dev:
            continue
        _check_finite(n)
        key, fp = (dev, int(n["meta"]["night_index"])), _fingerprint(n)
        if key in seen_idx or fp in seen_log:
            dup.add(dev)
            continue
        seen_idx.add(key)
        seen_log.add(fp)
        by_dev[dev].append(analyze_night(n, c))
    devices = {d: _device(r, c, ("duplicate_night",) if d in dup else ()) for d, r in by_dev.items()}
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
