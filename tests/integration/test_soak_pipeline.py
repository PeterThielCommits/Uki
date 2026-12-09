"""[SIMULATION] end-to-end: RC thermal model + governor -> signed soak_night.v1 log -> Gate 2 analyzer (ADR-0014/15).
Never evidence: every log here is synthetic=True."""

from dataclasses import replace

from uki.eval.gate2 import Criteria, analyze_night, gate_verdict
from uki.runtime.sim import ANDROID_MODEL, ThermalModel, simulate_soak
from uki.runtime.soaklog import verify
from uki.runtime.thermal import ANDROID, IOS

KEY = bytes(range(32, 64))
CRIT = Criteria(status="fixed", max_night_min=360, min_nights=3, min_planned_tokens=100_000, max_consecutive_hot_min=10,
                min_cool_break_min=5, max_throughput_drop=1.0, max_battery_temp_c=60.0, require_signed=True,
                target_devices={"d1": "ios", "d3": "android"})  # fmt: skip


def _night(device="d1", gov=IOS, model=None, night=0, tps=60.0):
    model = replace(model or ThermalModel(heat_c_per_min_full=0.8, tau_min=60.0), ambient_c=22.0 + night)  # nights differ
    os_name = "ios" if gov is IOS or gov.save_from == "serious" else "android"
    return simulate_soak(gov, model, device_id=device, os_name=os_name, night_index=night, planned_tokens=300_000,
                         tps=tps, key_id="sim-key", key=KEY)  # fmt: skip


def test_simulated_night_is_a_valid_signed_log_that_finishes_its_workload() -> None:
    n = _night()
    assert verify(n, {"sim-key": KEY}) and n["meta"]["synthetic"] is True
    assert n["outcome"]["completed"] and n["outcome"]["tokens_trained"] >= 300_000
    r = analyze_night(n, CRIT, keys={"sim-key": KEY})
    assert not ({"workload_mismatch", "log_incomplete", "sampling_gap", "unsigned_or_tampered"} & set(r.failures))


def test_budget_governor_passes_the_hot_run_rule_and_the_old_one_does_not() -> None:
    assert "overheat_consecutive" not in analyze_night(_night(), CRIT, keys={"sim-key": KEY}).failures
    old = _night(gov=replace(IOS, max_hot_run_s=None))
    assert "overheat_consecutive" in analyze_night(old, CRIT, keys={"sim-key": KEY}).failures


def test_android_pipeline_and_gate_verdict() -> None:
    nights = [_night("d1", night=i) for i in range(3)]
    nights += [_night("d3", gov=ANDROID, model=ANDROID_MODEL, night=i) for i in range(3)]
    v = gate_verdict(nights, CRIT, allow_synthetic=True, keys={"sim-key": KEY})
    assert v.devices["d3"].nights == 3 and v.devices["d1"].nights == 3
    assert gate_verdict(nights, CRIT, keys={"sim-key": KEY}).verdict == "FAIL"  # synthetic never counts by default


def test_workload_longer_than_the_window_is_not_completed() -> None:
    n = simulate_soak(IOS, ThermalModel(), device_id="d1", os_name="ios", night_index=0, planned_tokens=10**8,
                      tps=1.0, key_id="sim-key", key=KEY, max_minutes=30)  # fmt: skip
    assert not n["outcome"]["completed"] and n["outcome"]["abort_reason"] == "E_WINDOW_EXHAUSTED"
