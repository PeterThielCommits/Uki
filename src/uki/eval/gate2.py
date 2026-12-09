"""Gate 2 analyzer (9.2, 9.4): measured night logs -> per-device and gate verdicts under fixed criteria.

Rules that make the gate impossible to game:
- criteria are read from configs/gate2_criteria.yaml and type-checked; while `status != fixed` (ADR-0013 not signed
  off) the analyzer never outputs PASS — at most PROVISIONAL;
- synthetic logs (meta.synthetic = true) are ignored unless a test explicitly allows them;
- a target device with no (or fewer than min_nights distinct) measured nights FAILS;
- the night length is measured from the samples (from t_s = 0, the night start), never only taken from the
  self-reported outcome; an unlogged head of the night is a sampling gap;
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_serializer, field_validator, model_validator

from uki.core.errors import ErrorCode, UkiError
from uki.core.frozen import FrozenMap
from uki.core.fsutil import read_capped
from uki.core.schema import is_valid
from uki.eval.gate2_integrity import governor_failures, load_keys, load_manifest, set_failures
from uki.runtime.hotrun import longest_hot_run_s
from uki.runtime.soaklog import OS_STATES, DeviceKey, verify

OsName = Literal["ios", "android"]
STATES = OS_STATES  # one list per OS, shared with the device-side recorder (ADR-0015)
HOT: Mapping[str, frozenset[str]] = FrozenMap({
    "ios": frozenset({"serious", "critical"}),
    "android": frozenset({"severe", "critical", "emergency", "shutdown"}),
})  # fmt: skip
SAMPLE_S = 30.0  # protocol 9.2 cadence
MAX_GAP_S = 4 * SAMPLE_S  # a longer hole in the log means the night is not observed
WINDOW_MIN = 30.0  # throughput windows at start / end of the night (shrunk to a third of short nights)
WORKLOAD_TOL = 0.10  # reported tokens_trained vs ∫ tokens_per_s dt over the samples
MIN_TEMP_COVERAGE = 0.95  # Android: share of samples that must carry a battery temperature
MAX_LOG_BYTES = 8 * 1024 * 1024  # 5000 samples fit in ~1 MB; never parse an unbounded file
# reasons that do not depend on the [PROPOSAL] thresholds X / Y / Z: they FAIL even while criteria are a proposal
# coolest -> hottest (Apple ProcessInfo.ThermalState, Android THERMAL_STATUS_*), for the allowed_duty table check
STATE_ORDER: Mapping[str, tuple[str, ...]] = FrozenMap({
    "ios": ("nominal", "fair", "serious", "critical"),
    "android": ("none", "light", "moderate", "severe", "critical", "emergency", "shutdown"),
})  # fmt: skip
_FIXED_REASONS = frozenset({
    "duration", "not_completed", "too_few_nights", "not_measured", "log_incomplete", "sampling_gap",
    "thermal_state_os_mismatch", "os_mismatch", "duplicate_night", "battery_temp_missing", "throughput_unmeasurable",
    "timestamps_not_increasing", "workload_incomplete", "workload_mismatch", "workload_too_small",
    "unsigned_or_tampered", "synthetic", "wrong_campaign", "night_gap", "mixed_campaigns", "manifest_mismatch",
    "governor_violation",
})  # fmt: skip
__all__ = [
    "Criteria",
    "analyze_night",
    "gate_verdict",
    "load_criteria",
    "load_keys",
    "load_manifest",
    "load_night",
    "render_md",
]
Verdict = Literal["PASS", "FAIL", "PROVISIONAL"]


class Criteria(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    status: Literal["proposal", "fixed"]
    max_night_min: float = Field(gt=0, le=1440, allow_inf_nan=False)
    min_nights: int = Field(ge=1, le=100)
    min_planned_tokens: int = Field(ge=1, le=1_000_000_000)  # a soak night must run a real night workload
    max_consecutive_hot_min: float = Field(ge=0, le=1440, allow_inf_nan=False)  # X
    min_cool_break_min: float = Field(
        ge=0, le=1440, allow_inf_nan=False
    )  # a hot run ends only after this much real cooling
    max_throughput_drop: float = Field(ge=0, le=1, allow_inf_nan=False)  # Y
    max_battery_temp_c: float = Field(gt=0, le=100, allow_inf_nan=False)  # Z
    target_devices: Mapping[str, OsName] = Field(min_length=1)
    require_signed: bool  # ADR-0015: only logs whose HMAC chain verifies count; no default, never silently off
    campaign_id: str | None  # pins the measurement campaign (no replay of older signed nights); required key
    # duty the shipped governor may use per OS state; pinned HERE so retuning thermal.py cannot silently change verdicts
    # on signed nights (review M7). None = invariant check off (proposal only); required key.
    allowed_duty: Mapping[str, Mapping[str, float]] | None

    @model_validator(mode="after")
    def _final_needs_evidence(self) -> Criteria:
        if self.status == "fixed" and not (self.require_signed and self.campaign_id and self.allowed_duty):
            raise ValueError("fixed criteria require signed logs, a pinned campaign_id and allowed_duty (review M3/M4/M7)")
        return self

    @field_validator("allowed_duty", mode="after")
    @classmethod
    def _duty_table(cls, v: Mapping[str, Mapping[str, float]] | None) -> Mapping[str, Mapping[str, float]] | None:
        if v is None:
            return None
        if set(v) != set(OS_STATES):
            raise ValueError("allowed_duty needs exactly the OS names")
        for os_name, table in v.items():
            if set(table) != set(OS_STATES[os_name]):
                raise ValueError("allowed_duty must list every thermal state of its OS")
            if not all(isinstance(x, float) and math.isfinite(x) and 0.0 <= x <= 1.0 for x in table.values()):
                raise ValueError("allowed duty must be a float in [0, 1]")
            order = [table[st] for st in STATE_ORDER[os_name]]
            if any(b > a for a, b in zip(order, order[1:], strict=False)) or table["critical"] != 0.0:
                raise ValueError("allowed duty must not rise with heat and must be 0 from critical on")
        return FrozenMap({k: FrozenMap(dict(t)) for k, t in v.items()})

    @field_serializer("allowed_duty")
    def _dump_duty(self, v: Mapping[str, Mapping[str, float]] | None) -> dict[str, dict[str, float]] | None:
        return None if v is None else {k: dict(t) for k, t in v.items()}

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
    """Untrusted file -> validated night, or UkiError(E_SCHEMA_INVALID); never any other exception."""

    def reject(_: str) -> NoReturn:  # NaN / Infinity are not JSON numbers (RFC 8259)
        _invalid()

    try:
        obj = json.loads(read_capped(path, MAX_LOG_BYTES).decode("utf-8"), parse_constant=reject)
    except (UkiError, ValueError, RecursionError):  # size/symlink, UTF-8, JSON syntax, >4300-digit ints, nesting
        _invalid()
    _validate(obj)
    return dict(obj)


def _validate(night: Any) -> None:
    if not isinstance(night, Mapping) or not is_valid("soak_night.v1", night):
        _invalid()
    _check_finite(night)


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


Interval = tuple[float, float, str, float]  # start s, end s, thermal state, tokens/s


def _intervals(samples: Sequence[Mapping[str, Any]]) -> list[Interval]:
    """Each sample covers [t_i, t_{i+1}); the last one covers one protocol cadence (timestamps strictly increase)."""
    ts = [float(s["t_s"]) for s in samples]
    ends = [*ts[1:], ts[-1] + SAMPLE_S]
    return [(a, b, s["thermal_state"], float(s["tokens_per_s"])) for a, b, s in zip(ts, ends, samples, strict=True)]


def _hot_run_min(iv: Sequence[Interval], hot: frozenset[str], cool_break_s: float) -> float:
    """Longest hot run in minutes, by the definition the governor also enforces online (ADR-0014)."""
    return longest_hot_run_s(((a, b, state in hot) for a, b, state, _ in iv), cool_break_s) / 60


MIN_DUTY = 0.05  # below this the interval counts as paused (no compute)
Rate = tuple[float, float]  # seconds of compute, tokens per compute-second


def _rates(samples: Sequence[Mapping[str, Any]], iv: Sequence[Interval]) -> list[Rate]:
    """Compute throughput per interval: tok/s ÷ duty when the governor's duty is logged (paused intervals carry no
    compute and are skipped), plain tok/s for logs without duty. Y then measures OS throttling, not our own duty."""
    logged = ["duty" in s and s["duty"] is not None for s in samples]
    if any(logged) and not all(logged):
        return []  # a mix would count unlogged pauses as full-duty compute: unmeasurable, never guessed
    out: list[Rate] = []
    for s, (a, b, _, tps) in zip(samples, iv, strict=True):
        duty = s.get("duty")
        if duty is None:
            out.append((b - a, tps))
        elif duty >= MIN_DUTY:  # a tiny self-reported duty would inflate tok/s ÷ duty
            out.append(((b - a) * duty, tps / duty))
    return out


def _window_mean(rates: Sequence[Rate], w: float) -> float:
    """Compute-time-weighted mean rate over the first `w` seconds of compute in `rates`."""
    num = den = 0.0
    for secs, rate in rates:
        take = min(secs, w - den)
        if take <= 0:
            break
        num, den = num + take * rate, den + take
    return num / den if den > 0 else 0.0


def _drop(rates: Sequence[Rate]) -> float | None:
    """1 − rate(last window) / rate(first window), windows = first / last 30 min of compute (a third of short
    nights, never overlapping); None if there is no compute or the start rate is 0."""
    total = sum(secs for secs, _ in rates)
    w = min(WINDOW_MIN * 60, total / 3)
    start = _window_mean(rates, w) if w > 0 else 0.0
    return None if start <= 0 else max(0.0, 1 - _window_mean(rates[::-1], w) / start)


def analyze_night(night: Mapping[str, Any], c: Criteria, keys: Mapping[str, DeviceKey] | None = None,
                  allow_synthetic: bool = False) -> NightResult:  # fmt: skip
    _validate(night)
    meta, out, samples = night["meta"], night["outcome"], list(night["samples"])
    os_name, reported = meta["os"], float(out["duration_min"])
    fails: list[str] = []
    if meta["synthetic"] and not allow_synthetic:
        fails.append("synthetic")  # never evidence unless a test or dry run opts in
    if c.require_signed and not verify(night, keys or {}):
        fails.append("unsigned_or_tampered")
    if c.campaign_id is not None and meta["campaign_id"] != c.campaign_id:
        fails.append("wrong_campaign")
    if not out["completed"]:
        fails.append("not_completed")
    if meta["device_id"] in c.target_devices and c.target_devices[meta["device_id"]] != os_name:
        fails.append("os_mismatch")
    if any(b["t_s"] <= a["t_s"] for a, b in zip(samples, samples[1:], strict=False)):
        fails.append("timestamps_not_increasing")  # restarts / merged runs / reordering: the night is not observed
    if "timestamps_not_increasing" in fails:  # schema guarantees ≥ 2 samples
        return NightResult(meta["device_id"], reported, 0.0, 0.0, None, {}, tuple(fails))
    iv = _intervals(samples)
    span_s = iv[-1][1]  # t_s counts from the night start: time before the first sample is night, just unobserved
    duration = max(reported, span_s / 60)
    if reported * 60 > span_s + MAX_GAP_S:
        fails.append("log_incomplete")
    if iv[0][0] > MAX_GAP_S or any(b - a > MAX_GAP_S for a, b, _, _ in iv):
        fails.append("sampling_gap")  # a hole at the head of the night is as unobserved as one in the middle
    if any(s["thermal_state"] not in STATES[os_name] for s in samples):
        fails.append("thermal_state_os_mismatch")
    fails += _workload_failures(meta, out, iv, c)
    if c.allowed_duty is not None:
        fails += governor_failures(samples, c.allowed_duty[os_name])
    by_state: dict[str, float] = {}
    for a, b, state, _ in iv:
        by_state[state] = by_state.get(state, 0.0) + (b - a) / 60
    hot_run = _hot_run_min(iv, HOT[os_name], c.min_cool_break_min * 60)
    drop = _drop(_rates(samples, iv))
    temps = [float(s["battery_temp_c"]) for s in samples if s.get("battery_temp_c") is not None]
    checks = (("duration", duration > c.max_night_min),
              ("overheat_consecutive", hot_run > c.max_consecutive_hot_min),
              ("throughput_unmeasurable", drop is None),
              ("throughput_drop", drop is not None and drop > c.max_throughput_drop),
              ("battery_temp_missing", os_name == "android" and len(temps) < MIN_TEMP_COVERAGE * len(samples)),
              ("battery_temp", bool(temps) and max(temps) > c.max_battery_temp_c))  # fmt: skip
    fails += [name for name, bad in checks if bad]
    return NightResult(meta["device_id"], duration, hot_run, drop or 0.0, max(temps) if temps else None, by_state,
                       tuple(fails))  # fmt: skip


def _workload_failures(
    meta: Mapping[str, Any], out: Mapping[str, Any], iv: Sequence[Interval], c: Criteria
) -> list[str]:
    planned, trained = int(meta["planned_tokens"]), int(out["tokens_trained"])
    integrated = sum((b - a) * tps for a, b, _, tps in iv)
    checks = (("workload_too_small", planned < c.min_planned_tokens),
              ("workload_incomplete", bool(out["completed"]) and trained < planned),
              ("workload_mismatch", abs(integrated - trained) > WORKLOAD_TOL * max(trained, integrated, 1.0)))  # fmt: skip
    return [name for name, bad in checks if bad]


def _fingerprint(night: Mapping[str, Any]) -> str:
    """Normalised content: order, int/float spelling, optional null keys and a constant time shift do not matter."""
    smp = sorted(night["samples"], key=lambda x: x["t_s"])
    t0 = float(smp[0]["t_s"]) if smp else 0.0
    temp = [x.get("battery_temp_c") for x in smp]
    rows = [(round(float(x["t_s"]) - t0, 3), round(float(x["tokens_per_s"]), 6), x["thermal_state"],
             None if tc is None else round(float(tc), 3)) for x, tc in zip(smp, temp, strict=True)]  # fmt: skip
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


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
    if c.status == "fixed" or set(reasons) & _FIXED_REASONS:  # an integrity failure is never softened
        return DeviceVerdict("FAIL", tuple(reasons), len(results), span)
    return DeviceVerdict("PROVISIONAL", tuple(reasons), len(results), span)


def gate_verdict(nights: Iterable[Mapping[str, Any]], c: Criteria, allow_synthetic: bool = False,
                 keys: Mapping[str, DeviceKey] | None = None,
                 manifests: Sequence[Mapping[str, Any]] = ()) -> GateVerdict:  # fmt: skip
    """Each (device, night_index) and each distinct sample log counts once; a repeat marks the device duplicate_night.
    The remaining set per device must be gap-free, one campaign and (if signing is required) match its manifest."""
    nights = list(nights)
    for n in nights:
        _validate(n)
    usable = [n for n in nights if allow_synthetic or not n["meta"]["synthetic"]]
    kept: dict[str, list[Mapping[str, Any]]] = {d: [] for d in c.target_devices}
    dup: set[str] = set()
    seen_idx: set[tuple[str, int]] = set()
    seen_log: set[str] = set()
    for n in usable:
        dev = n["meta"]["device_id"]
        if dev not in kept:
            continue
        key, fp = (dev, int(n["meta"]["night_index"])), _fingerprint(n)
        if key in seen_idx or fp in seen_log:
            dup.add(dev)
            continue
        seen_idx.add(key)
        seen_log.add(fp)
        kept[dev].append(n)
    devices = {}
    for d, ns in kept.items():
        extra = ["duplicate_night"] if d in dup else []
        extra += set_failures(ns, manifests, keys or {}, c.require_signed)
        devices[d] = _device([analyze_night(n, c, keys, allow_synthetic) for n in ns], c, extra)
    verdicts = {v.verdict for v in devices.values()}
    gate: Verdict = (
        "FAIL" if "FAIL" in verdicts or not devices else ("PROVISIONAL" if "PROVISIONAL" in verdicts else "PASS")
    )
    return GateVerdict(gate, devices)


def render_md(v: GateVerdict, c: Criteria) -> str:
    rows = ["| device | nights | night min / median / max (min) | verdict | reasons |", "|---|---|---|---|---|"]
    for d, r in v.devices.items():
        span = "—" if r.duration_min is None else " / ".join(f"{x:.0f}" for x in r.duration_min)
        rows.append(f"| {d} | {r.nights} | {span} | {r.verdict} | {', '.join(r.reasons) or '—'} |")
    signed = "required" if c.require_signed else "NOT required"
    head = (
        f"Gate 2 verdict: **{v.verdict}** (criteria status: {c.status}; ≤ {c.max_night_min:.0f} min, ≥ {c.min_nights} "
        f"nights; signed logs: {signed}; campaign: {c.campaign_id or 'not pinned'})"
    )
    return head + "\n\n" + "\n".join(rows)
