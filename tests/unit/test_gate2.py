"""Gate 2 analyzer (9.2/9.4): night logs -> per-device and gate verdict under FIXED criteria.
All logs here are SYNTHETIC test fixtures, never evidence."""

import json
from pathlib import Path

import pytest

from uki.core.errors import UkiError
from uki.eval.gate2 import Criteria, analyze_night, gate_verdict, load_criteria, load_night

CRIT = Criteria(max_night_min=360, max_consecutive_hot_min=10, min_cool_break_min=5, max_throughput_drop=0.30,
                max_battery_temp_c=42.0, min_nights=3, status="fixed", target_devices={"d1": "ios", "d2": "ios"})  # fmt: skip


def _night(device="d1", minutes=300, hot_from=None, hot_len=0, drop=0.1, temp=38.0, completed=True, os_name="ios",
           night=1):  # fmt: skip
    states = ("nominal", "serious") if os_name == "ios" else ("none", "severe")
    samples = []
    for k in range(int(minutes * 2)):
        t = k * 30
        hot = hot_from is not None and hot_from * 60 <= t < (hot_from + hot_len) * 60
        frac = k / max(1, minutes * 2 - 1)
        jitter = 0.001 * night + (0.0005 if device == "d2" else 0.0)  # distinct nights are distinct logs
        samples.append({"t_s": t, "tokens_per_s": 100.0 * (1 - drop * frac) + jitter, "thermal_state": states[hot],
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
    assert v.devices["d1"].reasons == ("too_few_nights",)


def test_one_bad_night_fails_device() -> None:
    nights = [_night("d1", night=i) for i in range(3)] + [_night("d1", minutes=400, night=9)]
    nights += [_night("d2", night=i) for i in range(3)]
    v = gate_verdict(nights, CRIT, allow_synthetic=True)
    assert v.devices["d1"].verdict == "FAIL" and v.verdict == "FAIL"
    assert v.devices["d1"].duration_min == (300.0, 300.0, 400.0)  # min / median / max


def test_proposal_criteria_can_never_pass() -> None:
    """Thresholds not yet fixed by ADR => verdict is at most PROVISIONAL (cannot move a gate by tuning X/Y)."""
    crit = Criteria(**{**CRIT.model_dump(), "status": "proposal"})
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


# --- review of 4198ae9: every way a failing night could pass -----------------------------------------------------------
def _write(tmp_path: Path, text: str) -> Path:
    f = tmp_path / "n.json"
    f.write_text(text, encoding="utf-8")
    return f


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(tmp_path: Path, token: str) -> None:
    text = json.dumps(_night(minutes=10)).replace('"duration_min": 10.0', f'"duration_min": {token}')
    with pytest.raises(UkiError):
        load_night(_write(tmp_path, text))
    n = _night(minutes=10)
    n["samples"][3]["battery_temp_c"] = float("nan")
    with pytest.raises(UkiError):
        analyze_night(n, CRIT)
    n = _night(minutes=10)
    n["samples"][0]["tokens_per_s"] = float("inf")
    with pytest.raises(UkiError):
        analyze_night(n, CRIT)


def test_thermal_words_must_belong_to_the_logged_os() -> None:
    n = _night()
    for smp in n["samples"]:
        smp["thermal_state"] = "severe"  # an Android word in an iOS log must not read as "cool"
    assert "thermal_state_os_mismatch" in analyze_night(n, CRIT).failures


def test_night_os_must_match_the_target_device() -> None:
    nights = [_night("d1", night=i, os_name="android") for i in range(3)]
    v = gate_verdict(nights, CRIT, allow_synthetic=True)
    assert v.devices["d1"].verdict == "FAIL" and "os_mismatch" in v.devices["d1"].reasons


def test_duplicate_nights_are_not_counted_twice() -> None:
    n = _night("d1", night=1)
    v = gate_verdict([n, n, n], CRIT, allow_synthetic=True)
    assert v.devices["d1"].verdict == "FAIL" and "duplicate_night" in v.devices["d1"].reasons
    renumbered = [{**n, "meta": {**n["meta"], "night_index": i}} for i in range(3)]  # same samples, new index
    v = gate_verdict(renumbered, CRIT, allow_synthetic=True)
    assert "duplicate_night" in v.devices["d1"].reasons


def test_night_length_comes_from_samples_and_logs_must_cover_it() -> None:
    n = _night(minutes=300)
    n["outcome"]["duration_min"] = 10.0  # self-reported short night
    assert analyze_night(n, CRIT).duration_min == pytest.approx(300.0, abs=0.5)
    short = _night(minutes=10)
    short["outcome"]["duration_min"] = 300.0  # log cut short
    assert "log_incomplete" in analyze_night(short, CRIT).failures
    for samples in ([], _night(minutes=10)["samples"][:1]):
        r = analyze_night({**short, "samples": samples}, CRIT)
        assert "log_incomplete" in r.failures


def test_schema_needs_two_samples_and_consistent_outcome(tmp_path: Path) -> None:
    n = _night(minutes=10)
    n["samples"] = n["samples"][:1]
    with pytest.raises(UkiError):
        load_night(_write(tmp_path, json.dumps(n)))
    n = _night(minutes=10)
    n["outcome"]["abort_reason"] = "E_THERMAL_CRITICAL"  # completed=true with an abort reason
    with pytest.raises(UkiError):
        load_night(_write(tmp_path, json.dumps(n)))


def test_sampling_gap_fails_the_night() -> None:
    n = _night(minutes=300)
    n["samples"] = [s for s in n["samples"] if not 3600 <= s["t_s"] < 3600 + 3 * 3600]
    assert "sampling_gap" in analyze_night(n, CRIT).failures


def test_throughput_windows_start_at_first_sample() -> None:
    n = _night(minutes=300, drop=0.9)
    for smp in n["samples"]:
        smp["t_s"] += 3600
    assert "throughput_drop" in analyze_night(n, CRIT).failures
    assert "throughput_drop" in analyze_night(_night(minutes=20, drop=0.9), CRIT).failures  # windows never overlap
    warm = _night(minutes=300)
    for smp in warm["samples"][:60]:
        smp["tokens_per_s"] = 0.0
    assert "throughput_unmeasurable" in analyze_night(warm, CRIT).failures


def test_a_short_cool_dip_does_not_reset_the_hot_run() -> None:
    n = _night(minutes=300, hot_from=0, hot_len=300)
    for k in range(19, len(n["samples"]), 19):  # one nominal sample every 9.5 min
        n["samples"][k]["thermal_state"] = "nominal"
    r = analyze_night(n, CRIT)
    assert "overheat_consecutive" in r.failures and r.max_consecutive_hot_min > 200
    n = _night(minutes=300, hot_from=10, hot_len=8)
    m = _night(minutes=300, hot_from=30, hot_len=8)
    for a, b in zip(n["samples"], m["samples"], strict=True):
        if b["thermal_state"] == "serious":
            a["thermal_state"] = "serious"  # two 8-min runs with 12 min of real cooling between them
    assert analyze_night(n, CRIT).ok


def test_android_night_needs_battery_temperature() -> None:
    n = _night(os_name="android")
    for smp in n["samples"]:
        smp["battery_temp_c"] = None
    assert "battery_temp_missing" in analyze_night(n, CRIT).failures


@pytest.mark.parametrize(
    "patch",
    ["target_devices: d1\n", "target_devices: {d1: windows}\n", "max_night_min: .inf\n", "min_nights: 0\n",
     "max_throughput_drop: 1.5\n", "min_nights: 3.5\n", "max_night_min: '360'\n"],
)  # fmt: skip
def test_criteria_types_are_validated(tmp_path: Path, patch: str) -> None:
    good = (Path(__file__).resolve().parents[2] / "configs" / "gate2_criteria.yaml").read_text(encoding="utf-8")
    key = patch.split(":")[0]
    lines, skipping = [], False
    for ln in good.splitlines(keepends=True):
        skipping = ln.startswith(key + ":") or (skipping and ln.startswith("  "))  # drop the key and its block
        if not skipping:
            lines.append(ln)
    c = tmp_path / "c.yaml"
    c.write_text("".join(lines) + patch, encoding="utf-8")
    with pytest.raises(UkiError):
        load_criteria(c)
