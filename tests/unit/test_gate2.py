"""Gate 2 analyzer (9.2/9.4): night logs -> per-device and gate verdict under FIXED criteria.
All logs here are SYNTHETIC test fixtures, never evidence."""

import json
from pathlib import Path

import pytest

from uki.core.errors import UkiError
from uki.eval.gate2 import Criteria, analyze_night, gate_verdict, load_criteria, load_night

CRIT = Criteria(max_night_min=360, max_consecutive_hot_min=10, max_throughput_drop=0.30, max_battery_temp_c=42.0,
                min_nights=3, status="fixed", target_devices=("d1", "d2"))  # fmt: skip


def _night(device="d1", minutes=300, hot_from=None, hot_len=0, drop=0.1, temp=38.0, completed=True, os_name="ios",
           night=1):  # fmt: skip
    states = ("nominal", "serious") if os_name == "ios" else ("none", "severe")
    samples = []
    for k in range(int(minutes * 2)):
        t = k * 30
        hot = hot_from is not None and hot_from * 60 <= t < (hot_from + hot_len) * 60
        frac = k / max(1, minutes * 2 - 1)
        samples.append({"t_s": t, "tokens_per_s": 100.0 * (1 - drop * frac), "thermal_state": states[hot],
                        "battery_temp_c": temp if os_name == "android" else None, "battery_pct": 60.0,
                        "charging": True, "rss_mb": 1500.0})  # fmt: skip
    return {"meta": {"protocol": "9.2-v1", "device_id": device, "os": os_name, "os_version": "26", "night_index": night,
                     "model_step": "qwen3-1.7b", "ambient_c": 22.0, "synthetic": True},
            "samples": samples,
            "outcome": {"completed": completed, "duration_min": float(minutes), "abort_reason": None if completed else "E_THERMAL_CRITICAL"}}  # fmt: skip


def test_clean_night_passes() -> None:
    r = analyze_night(_night(), CRIT)
    assert r.ok and r.duration_min == 300 and r.max_consecutive_hot_min == 0


def test_long_night_fails() -> None:
    r = analyze_night(_night(minutes=361), CRIT)
    assert not r.ok and "duration" in r.failures


def test_consecutive_hot_counts_runs_not_total() -> None:
    r = analyze_night(_night(hot_from=10, hot_len=10), CRIT)
    assert r.max_consecutive_hot_min == pytest.approx(10.0) and r.ok
    r = analyze_night(_night(hot_from=10, hot_len=10.5), CRIT)
    assert "overheat_consecutive" in r.failures


def test_throughput_drop_and_battery_temp() -> None:
    assert "throughput_drop" in analyze_night(_night(drop=0.5), CRIT).failures
    r = analyze_night(_night(os_name="android", temp=43.0), CRIT)
    assert "battery_temp" in r.failures


def test_incomplete_night_fails() -> None:
    assert "not_completed" in analyze_night(_night(completed=False), CRIT).failures


def test_device_needs_min_nights_and_all_targets() -> None:
    nights = [_night("d1", night=i) for i in range(3)]
    v = gate_verdict(nights, CRIT, allow_synthetic=True)
    assert v.devices["d1"].verdict == "PASS" and v.devices["d2"].verdict == "FAIL"
    assert v.devices["d2"].reasons == ("not_measured",) and v.verdict == "FAIL"
    v = gate_verdict(nights + [_night("d2", night=i) for i in range(3)], CRIT, allow_synthetic=True)
    assert v.verdict == "PASS"
    v = gate_verdict(nights[:2] + [_night("d2", night=i) for i in range(3)], CRIT, allow_synthetic=True)
    assert v.devices["d1"].reasons == ("nights<3",)


def test_one_bad_night_fails_device() -> None:
    nights = [_night("d1", night=i) for i in range(3)] + [_night("d1", minutes=400, night=9)]
    nights += [_night("d2", night=i) for i in range(3)]
    v = gate_verdict(nights, CRIT, allow_synthetic=True)
    assert v.devices["d1"].verdict == "FAIL" and v.verdict == "FAIL"
    assert v.devices["d1"].duration_min == (300.0, 300.0, 400.0)  # min / median / max


def test_proposal_criteria_can_never_pass() -> None:
    """Thresholds not yet fixed by ADR => verdict is at most PROVISIONAL (cannot move a gate by tuning X/Y)."""
    crit = Criteria(**{**CRIT.__dict__, "status": "proposal"})
    nights = [_night(d, night=i) for d in ("d1", "d2") for i in range(3)]
    v = gate_verdict(nights, crit, allow_synthetic=True)
    assert v.verdict == "PROVISIONAL" and all(d.verdict == "PROVISIONAL" for d in v.devices.values())


def test_no_logs_is_fail_not_measured() -> None:
    v = gate_verdict([], CRIT, allow_synthetic=True)
    assert v.verdict == "FAIL" and all(d.reasons == ("not_measured",) for d in v.devices.values())


def test_synthetic_logs_never_count_as_evidence() -> None:
    nights = [_night(d, night=i) for d in ("d1", "d2") for i in range(3)]
    v = gate_verdict(nights, CRIT, allow_synthetic=False)
    assert v.verdict == "FAIL" and v.devices["d1"].reasons == ("not_measured",)


def test_loaders_validate(tmp_path: Path) -> None:
    f = tmp_path / "n.json"
    f.write_text(json.dumps(_night()), encoding="utf-8")
    assert load_night(f)["meta"]["device_id"] == "d1"
    bad = _night()
    bad["samples"][0]["thermal_state"] = 3
    f.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(UkiError):
        load_night(f)
    c = tmp_path / "c.yaml"
    c.write_text("max_night_min: 360\nstatus: proposal\n", encoding="utf-8")
    with pytest.raises(UkiError):
        load_criteria(c)


def test_shipped_criteria_file_is_proposal_with_fixed_gate_threshold() -> None:
    crit = load_criteria(Path(__file__).resolve().parents[2] / "configs" / "gate2_criteria.yaml")
    assert crit.max_night_min == 360 and crit.min_nights == 3 and crit.status == "proposal"
    assert len(crit.target_devices) == 4


def test_minutes_by_state_use_real_intervals() -> None:
    n = _night(minutes=60, hot_from=30, hot_len=10)
    r = analyze_night(n, CRIT)
    assert sum(r.minutes_by_state.values()) == pytest.approx(60.0)
    assert r.minutes_by_state["serious"] == pytest.approx(10.0)


def test_render_md_lists_every_target() -> None:
    from uki.eval.gate2 import render_md

    md = render_md(gate_verdict([], CRIT), CRIT)
    assert "FAIL" in md and "| d1 |" in md and "| d2 |" in md
