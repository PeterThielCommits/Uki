"""Gate 2 analyzer (9.2/9.4): night logs -> per-device and gate verdict under FIXED criteria.
All logs here are SYNTHETIC test fixtures, never evidence."""

import json
from pathlib import Path

import pytest

from uki.core.errors import UkiError
from uki.eval import gate2 as _g
from uki.eval.gate2 import Criteria, gate_verdict, load_criteria, load_night
from uki.runtime.soaklog import DeviceKey, SecretKey
from uki.runtime.thermal import ANDROID, IOS


def analyze_night(n, c, keys=None, allow_synthetic=True):  # fixtures here are synthetic by construction
    return _g.analyze_night(n, c, keys, allow_synthetic)


CRIT = Criteria(max_night_min=360, max_consecutive_hot_min=10, min_cool_break_min=5, max_throughput_drop=0.30,
                max_battery_temp_c=42.0, min_nights=3, min_planned_tokens=100_000, status="proposal", require_signed=False, campaign_id=None,
                allowed_duty={"ios": dict(IOS.duty), "android": dict(ANDROID.duty)},
                target_devices={"d1": "ios", "d2": "ios"}).model_copy(update={"status": "fixed"})  # fmt: skip
# model_copy skips the validator on purpose: unit fixtures are unsigned, real fixed criteria must be signed (tested below)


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
    tokens = int(sum(smp["tokens_per_s"] * 30 for smp in samples))  # what the device reports it trained
    return {"meta": {"protocol": "9.2-v1", "device_id": device, "os": os_name, "os_version": "26", "night_index": night,
                     "model_step": "qwen3-1.7b", "campaign_id": "c1", "started_at": "2026-01-01T22:00:00Z", "ambient_c": 22.0, "synthetic": True, "planned_tokens": max(1, tokens)},
            "samples": samples,
            "outcome": {"completed": completed, "duration_min": float(minutes), "tokens_trained": tokens,
                        "abort_reason": None if completed else "E_THERMAL_CRITICAL"}}  # fmt: skip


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
    for samples in ([], _night(minutes=10)["samples"][:1]):  # schema: ≥ 2 samples, checked in memory too
        with pytest.raises(UkiError):
            analyze_night({**short, "samples": samples}, CRIT)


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


# --- security re-review of 1355791 -------------------------------------------------------------------------------------
def _real(n):
    return {**n, "meta": {**n["meta"], "synthetic": False}}


def test_timestamps_must_strictly_increase() -> None:
    n = _night(minutes=300)
    restarted = n["samples"][:300] + [{**smp, "t_s": smp["t_s"]} for smp in n["samples"][:300]]  # timer reset
    assert "timestamps_not_increasing" in analyze_night({**n, "samples": restarted}, CRIT).failures
    assert "timestamps_not_increasing" in analyze_night({**n, "samples": n["samples"][::-1]}, CRIT).failures


def test_the_planned_workload_must_be_done_and_match_the_samples() -> None:
    n = _night(minutes=300)
    short = {**n, "outcome": {**n["outcome"], "tokens_trained": n["meta"]["planned_tokens"] // 2}}
    assert "workload_incomplete" in analyze_night(short, CRIT).failures
    inflated = {**n, "outcome": {**n["outcome"], "tokens_trained": n["outcome"]["tokens_trained"] * 2},
                "meta": {**n["meta"], "planned_tokens": n["outcome"]["tokens_trained"] * 2}}  # fmt: skip
    assert "workload_mismatch" in analyze_night(inflated, CRIT).failures
    tiny = _night(minutes=1)  # a "night" of one minute proves nothing about a real workload
    assert "workload_too_small" in analyze_night(tiny, CRIT).failures


def test_duplicate_detection_survives_reformatting() -> None:
    base = _real(_night("d1", night=0))
    floats = {**base, "meta": {**base["meta"], "night_index": 1},
              "samples": [{**smp, "t_s": float(smp["t_s"]) + 600.0, "thermal_headroom": None} for smp in base["samples"]]}  # fmt: skip
    v = gate_verdict([base, floats, _real(_night("d1", night=2))], CRIT)
    assert "duplicate_night" in v.devices["d1"].reasons and v.devices["d1"].verdict == "FAIL"


def test_integrity_failure_is_never_softened_by_a_threshold_failure() -> None:
    crit = Criteria(**{**CRIT.model_dump(), "status": "proposal"})
    nights = [_night("d1", night=i, drop=0.5) for i in range(2)]  # too_few_nights + throughput_drop
    v = gate_verdict(nights, crit, allow_synthetic=True)
    assert v.devices["d1"].verdict == "FAIL"


def test_zero_cool_break_still_sees_continuous_heat() -> None:
    crit = CRIT.model_copy(update={"min_cool_break_min": 0})
    r = analyze_night(_night(minutes=300, hot_from=0, hot_len=300), crit)
    assert r.max_consecutive_hot_min == pytest.approx(300.0) and "overheat_consecutive" in r.failures


@pytest.mark.parametrize(
    "blob",
    [b"{not json", b"\xff\xfe\x00", b"[" * 100_000 + b"]" * 100_000, b'{"a": ' + b"9" * 5000 + b"}",
     b" " * (9 * 1024 * 1024)],
)  # fmt: skip
def test_malformed_files_raise_uki_error_only(tmp_path: Path, blob: bytes) -> None:
    f = tmp_path / "n.json"
    f.write_bytes(blob)
    with pytest.raises(UkiError):
        load_night(f)


@pytest.mark.parametrize(
    ("where", "value"),
    [("t_s", 10**400), ("tokens_per_s", 1.7e308), ("battery_temp_c", -273.0), ("rss_mb", 1e300)],
)  # fmt: skip
def test_schema_bounds_reject_absurd_numbers(tmp_path: Path, where: str, value: float) -> None:
    n = _night(minutes=10, os_name="android")
    n["samples"][-1][where] = value
    with pytest.raises(UkiError):
        load_night(_write(tmp_path, json.dumps(n)))


def test_android_needs_battery_temperature_on_almost_every_sample() -> None:
    n = _night(os_name="android", temp=55.0)
    for smp in n["samples"][1:]:
        smp["battery_temp_c"] = None
    n["samples"][0]["battery_temp_c"] = 30.0
    assert "battery_temp_missing" in analyze_night(n, CRIT).failures


def test_throughput_windows_are_time_weighted() -> None:
    n = _night(minutes=300, drop=0.6)
    end = n["samples"][-1]["t_s"]
    burst = [{**n["samples"][-1], "t_s": end + 0.01 * (k + 1), "tokens_per_s": 100.0} for k in range(1000)]
    r = analyze_night({**n, "samples": n["samples"] + burst}, CRIT)
    assert "throughput_drop" in r.failures


def test_in_memory_logs_are_validated_too() -> None:
    n = _night()
    for smp in n["samples"]:
        smp["tokens_per_s"] = True
    with pytest.raises(UkiError):
        analyze_night(n, CRIT)
    with pytest.raises(UkiError):
        gate_verdict([{"meta": {"synthetic": False, "device_id": "d1"}}], CRIT)


# --- ADR-0015: signed soak logs --------------------------------------------------------------------------------------
KEY = bytes(range(32))
KEYS = {"dev-d1": DeviceKey("d1", SecretKey(KEY))}


def _sign(n, key=KEY, key_id="dev-d1"):
    from uki.runtime.soaklog import SoakRecorder

    rec = SoakRecorder.start(n["meta"], key_id=key_id, key=key)
    for smp in n["samples"]:
        rec = rec.add(smp)
    return rec.finish(n["outcome"])


def _signed_crit(**kw):
    return Criteria(**{**CRIT.model_dump(), "status": "proposal", "require_signed": True, **kw})


def test_signed_criteria_accept_only_verified_logs() -> None:
    crit = _signed_crit()
    signed = _sign(_night())
    assert analyze_night(signed, crit, keys=KEYS).ok
    assert "unsigned_or_tampered" in analyze_night(_night(), crit, keys=KEYS).failures
    assert "unsigned_or_tampered" in analyze_night(signed, crit, keys={}).failures
    tampered = {**signed, "samples": [{**smp, "thermal_state": "nominal"} for smp in signed["samples"]]}
    tampered["samples"][0] = {**tampered["samples"][0], "tokens_per_s": 999.0}
    assert "unsigned_or_tampered" in analyze_night(tampered, crit, keys=KEYS).failures
    other = {"dev-d1": DeviceKey("d2", SecretKey(KEY))}  # a key bound to another device must not verify
    assert "unsigned_or_tampered" in analyze_night(signed, crit, keys=other).failures


def test_signed_gate_verdict_end_to_end() -> None:
    from uki.runtime.soaklog import sign_manifest

    crit = _signed_crit()
    keys = {f"dev-{d}": DeviceKey(d, SecretKey(KEY if d == "d1" else bytes(range(1, 33)))) for d in ("d1", "d2")}
    raw = {"d1": ("dev-d1", KEY), "d2": ("dev-d2", bytes(range(1, 33)))}
    nights = [_sign(_night(d, night=i), key=raw[d][1], key_id=raw[d][0]) for d in ("d1", "d2") for i in range(3)]
    mans = [sign_manifest("c1", d, [n["integrity"]["chain_head"] for n in nights if n["meta"]["device_id"] == d],
                          key_id=raw[d][0], key=raw[d][1]) for d in ("d1", "d2")]  # fmt: skip
    fixed = crit.model_copy(update={"status": "fixed", "campaign_id": "c1"})
    assert gate_verdict(nights, fixed, allow_synthetic=True, keys=keys, manifests=mans).verdict == "PASS"
    assert gate_verdict(nights, fixed, allow_synthetic=True, keys=keys).verdict == "FAIL"  # no manifest
    assert gate_verdict(nights, fixed, allow_synthetic=False, keys=keys, manifests=mans).verdict == "FAIL"
    assert gate_verdict(nights, fixed, allow_synthetic=True).verdict == "FAIL"  # no keys
    wrong = fixed.model_copy(update={"campaign_id": "c2"})
    assert gate_verdict(nights, wrong, allow_synthetic=True, keys=keys, manifests=mans).verdict == "FAIL"


def test_fixed_criteria_must_require_signing_and_a_campaign() -> None:
    base = {**CRIT.model_dump(), "status": "fixed"}
    for kw in ({"require_signed": False, "campaign_id": "c1"}, {"require_signed": True, "campaign_id": None}):
        with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
            Criteria(**{**base, **kw})
    assert Criteria(**{**base, "require_signed": True, "campaign_id": "c1"}).status == "fixed"


def test_shipped_criteria_require_signed_logs() -> None:
    crit = load_criteria(Path(__file__).resolve().parents[2] / "configs" / "gate2_criteria.yaml")
    assert crit.require_signed is True


def test_require_signed_has_no_silent_default() -> None:
    raw = {k: v for k, v in CRIT.model_dump().items() if k != "require_signed"}
    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
        Criteria(**raw)


def test_keys_file_is_validated(tmp_path: Path) -> None:
    from uki.eval.gate2 import load_keys

    f = tmp_path / "keys.json"
    good = {"dev-d1": {"device_id": "d1", "key": KEY.hex()}}

    def put(obj, mode=0o600):
        f.write_text(json.dumps(obj) if not isinstance(obj, str) else obj, encoding="utf-8")
        f.chmod(mode)

    put(good)
    k = load_keys(f)
    assert k["dev-d1"].device_id == "d1" and k["dev-d1"].key.reveal() == KEY and KEY.hex() not in repr(k)
    other = bytes(range(9, 41)).hex()
    bads = [
        {"dev-d1": {"device_id": "d1", "key": "zz"}},
        {"dev-d1": {"device_id": "d1", "key": KEY.hex()[:32]}},
        {"Bad Id": good["dev-d1"]},
        {"dev-d1": KEY.hex()},
        ["x"],
        {},
        {"dev-d1": {"device_id": "d1", "key": "00" * 32}},
        {"dev-d1": {"device_id": "d1", "key": KEY.hex().upper()}},
        {"dev-d1": good["dev-d1"], "dev-d2": {"device_id": "d2", "key": KEY.hex()}},  # one key, two ids
        f'{{"dev-d1": {{"device_id": "d1", "key": "{KEY.hex()}"}}, "dev-d1": {{"device_id": "d2", "key": "{other}"}}}}',
    ]
    for bad in bads:
        put(bad)
        with pytest.raises(UkiError):
            load_keys(f)
    put(good, 0o644)  # group/world readable key file
    with pytest.raises(UkiError):
        load_keys(f)


# --- Y measures OS throttling, not the governor's own duty cycling -------------------------------------------------------
def test_throughput_drop_is_per_compute_second_when_duty_is_logged() -> None:
    n = _night(minutes=300, drop=0.0)
    for k, smp in enumerate(n["samples"]):
        smp["duty"] = 1.0 if k < 300 else 0.3  # governor cut duty to 0.3 in the second half
        smp["tokens_per_s"] = 100.0 * smp["duty"]  # same compute throughput: no OS throttling
    tokens = int(sum(smp["tokens_per_s"] * 30 for smp in n["samples"]))
    n["outcome"]["tokens_trained"] = tokens
    n["meta"]["planned_tokens"] = tokens
    r = analyze_night(n, CRIT)
    assert "throughput_drop" not in r.failures and r.throughput_drop == pytest.approx(0.0)
    for smp in n["samples"][300:]:
        smp["tokens_per_s"] = 100.0 * 0.3 * 0.5  # OS halves compute throughput: a real drop
    n["outcome"]["tokens_trained"] = int(sum(smp["tokens_per_s"] * 30 for smp in n["samples"]))
    assert "throughput_drop" in analyze_night(n, CRIT).failures


def test_paused_intervals_do_not_count_as_throughput() -> None:
    n = _night(minutes=300, drop=0.0)
    for k, smp in enumerate(n["samples"]):
        paused = 560 <= k < 600  # last 20 min paused (duty 0)
        smp["duty"], smp["tokens_per_s"] = (0.0, 0.0) if paused else (1.0, 100.0)
    n["outcome"]["tokens_trained"] = int(sum(smp["tokens_per_s"] * 30 for smp in n["samples"]))
    assert "throughput_drop" not in analyze_night(n, CRIT).failures


def test_duty_is_signed_and_bounded(tmp_path: Path) -> None:
    from uki.runtime.soaklog import sample_line

    base = {"t_s": 0, "tokens_per_s": 1.0, "thermal_state": "nominal", "battery_pct": 50.0, "charging": True,
            "rss_mb": 1.0}  # fmt: skip
    assert sample_line({**base, "duty": 0.3}) != sample_line({**base, "duty": 0.31})
    n = _night(minutes=10)
    n["samples"][0]["duty"] = 1.5
    with pytest.raises(UkiError):
        load_night(_write(tmp_path, json.dumps(n)))


def test_mixed_or_tiny_duty_makes_throughput_unmeasurable() -> None:
    n = _night(minutes=300, drop=0.0)
    for k, smp in enumerate(n["samples"]):
        if k < 400:
            smp["duty"] = 1.0  # the rest of the samples carry no duty at all
    assert "throughput_unmeasurable" in analyze_night(n, CRIT).failures
    m = _night(minutes=300, drop=0.0)
    for smp in m["samples"]:
        smp["duty"] = 1e-4
    assert "throughput_unmeasurable" in analyze_night(m, CRIT).failures


def test_a_log_that_breaks_the_governors_own_rules_fails_even_under_a_proposal() -> None:
    """R23 residual: a fabricated or patched night tends to compute where our governor never would."""
    n = _night(minutes=300)
    assert "governor_violation" not in analyze_night(n, CRIT).failures
    crit = [{**smp, "thermal_state": "critical"} for smp in n["samples"][10:13]]  # tokens while the OS says critical
    bad = {**n, "samples": [*n["samples"][:10], *crit, *n["samples"][13:]]}
    one = {**n, "samples": [*n["samples"][:10], crit[0], *n["samples"][11:]]}  # one sample at a transition: no verdict
    assert "governor_violation" not in analyze_night(one, CRIT).failures
    assert "governor_violation" in analyze_night(bad, CRIT).failures
    over = [{**smp, "duty": 1.0, "thermal_state": "serious" if k in (5, 6, 7) else smp["thermal_state"]}
            for k, smp in enumerate(n["samples"])]  # duty 1.0 at serious, sustained: the governor allows 0.3
    assert "governor_violation" in analyze_night({**n, "samples": over}, CRIT).failures
    paused = [{**smp, "duty": 0.0 if k in (7, 8, 9) else 1.0} for k, smp in enumerate(n["samples"])]  # tokens at 0
    assert "governor_violation" in analyze_night({**n, "samples": paused}, CRIT).failures
    proposal = CRIT.model_copy(update={"status": "proposal"})
    v = gate_verdict([{**bad, "meta": {**bad["meta"], "night_index": i}} for i in range(3)], proposal,
                     allow_synthetic=True)  # fmt: skip
    assert v.devices["d1"].verdict == "FAIL"


def test_governor_check_tolerates_legitimate_recorders() -> None:
    """Review H2: a recorder logging the previous interval's rate/duty next to the current state, a measured duty
    with jitter, or one critical sample with tokens (pause at a step boundary) is not a violation."""
    from dataclasses import replace

    from uki.runtime.sim import ANDROID_MODEL, ThermalModel, simulate_soak

    key = bytes(range(32, 64))
    logs = [simulate_soak(IOS, ThermalModel(heat_c_per_min_full=2.0, tau_min=60.0), device_id="d1", os_name="ios",
                          night_index=0, planned_tokens=100_000, tps=40.0, key_id="k", key=key),
            simulate_soak(ANDROID, replace(ANDROID_MODEL, heat_c_per_min_full=1.5, tau_min=60.0), device_id="d3",
                          os_name="android", night_index=0, planned_tokens=100_000, tps=40.0, key_id="k", key=key)]  # fmt: skip
    for n in logs:
        smp = n["samples"]
        assert "governor_violation" not in analyze_night(n, CRIT).failures
        lagged = [smp[0]] + [{**cur, "duty": prev["duty"], "tokens_per_s": prev["tokens_per_s"]}
                             for prev, cur in zip(smp, smp[1:], strict=False)]  # fmt: skip
        assert "governor_violation" not in analyze_night({**n, "samples": lagged}, CRIT).failures
        jitter = [{**s, "duty": round(min(1.0, s["duty"] * 1.005), 4)} for s in smp]  # measured duty, +0.5 %
        assert "governor_violation" not in analyze_night({**n, "samples": jitter}, CRIT).failures
    off = CRIT.model_copy(update={"allowed_duty": None})
    assert "governor_violation" not in analyze_night(bad_two := {**logs[0], "samples": [
        {**s, "thermal_state": "critical"} for s in logs[0]["samples"]]}, off).failures and bad_two


def test_allowed_duty_is_pinned_and_validated(tmp_path: Path) -> None:
    shipped = load_criteria(Path(__file__).resolve().parents[2] / "configs" / "gate2_criteria.yaml")
    assert shipped.allowed_duty is not None
    assert dict(shipped.allowed_duty["ios"]) == dict(IOS.duty)  # the shipped governor obeys the pinned table
    assert dict(shipped.allowed_duty["android"]) == dict(ANDROID.duty)
    base = {**CRIT.model_dump(), "status": "proposal"}  # fixed+unsigned would fail for another reason
    for bad in ({"ios": dict(IOS.duty)}, {"ios": {**IOS.duty, "fair": 1.5}, "android": dict(ANDROID.duty)},
                {"ios": {"nominal": 1.0}, "android": dict(ANDROID.duty)}):
        with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
            Criteria(**{**base, "allowed_duty": bad})
    with pytest.raises(Exception):  # noqa: B017
        Criteria(**{**base, "status": "fixed", "require_signed": True, "campaign_id": "c1", "allowed_duty": None})


def test_allowed_duty_must_be_a_governor_table() -> None:
    """Re-review LOW-5: duty never rises with heat, and the never-compute states are 0."""
    base = {**CRIT.model_dump(), "status": "proposal"}  # fixed+unsigned would fail for another reason
    assert Criteria(**base).allowed_duty is not None
    rising = {"ios": {**IOS.duty, "serious": 0.9}, "android": dict(ANDROID.duty)}
    crit_on = {"ios": {**IOS.duty, "critical": 1.0}, "android": dict(ANDROID.duty)}
    for bad in (rising, crit_on):
        with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
            Criteria(**{**base, "allowed_duty": bad})
