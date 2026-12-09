"""S2 · [SIMULATION] Gate 2 dry run: RC thermal model + governor -> signed soak logs -> analyzer under the SHIPPED
criteria (configs/gate2_criteria.yaml). Shows the whole measurement pipeline works end to end and how the governor
(with / without the ADR-0014 budget) fares against the proposed X / Y / Z. Logs are synthetic=True: never evidence.

Usage: python benchmarks/s2_soak_dryrun.py
"""

from __future__ import annotations

import secrets
from dataclasses import replace
from pathlib import Path
from typing import Any

from uki.eval.gate2 import analyze_night, gate_verdict, load_criteria
from uki.lab.runio import write_run
from uki.runtime.sim import ANDROID_MODEL, ThermalModel, simulate_soak
from uki.runtime.thermal import ANDROID, IOS, GovernorConfig

# per-target [ASSUMPTION] thermal models and sustained tok/s; illustrative only (no device data, Q1)
DEVICES: dict[str, tuple[str, ThermalModel, float]] = {
    "d1-iphone-flagship": ("ios", ThermalModel(heat_c_per_min_full=0.8, tau_min=45.0), 60.0),
    "d2-iphone-older": ("ios", ThermalModel(heat_c_per_min_full=1.5, tau_min=60.0), 35.0),
    "d3-android-flagship": ("android", replace(ANDROID_MODEL, heat_c_per_min_full=0.8, tau_min=45.0), 55.0),
    "d4-android-mid-kz": ("android", replace(ANDROID_MODEL, heat_c_per_min_full=1.5, tau_min=60.0), 25.0),
}
PLANNED = 100_000
NIGHTS = 3


def _logs(gov: dict[str, GovernorConfig], key: bytes) -> list[dict[str, Any]]:
    out = []
    for dev, (os_name, model, tps) in DEVICES.items():
        for i in range(NIGHTS):
            m = replace(model, ambient_c=22.0 + 2 * i)  # three different nights
            out.append(simulate_soak(gov[os_name], m, device_id=dev, os_name=os_name, night_index=i,
                                     planned_tokens=PLANNED, tps=tps, key_id="dryrun", key=key))  # fmt: skip
    return out


def main() -> None:
    crit = load_criteria(Path("configs/gate2_criteria.yaml"))
    key = secrets.token_bytes(32)  # ephemeral, in memory only
    keys = {"dryrun": key}
    governors = {"budget (ADR-0014)": {"ios": IOS, "android": ANDROID},
                 "no budget": {"ios": replace(IOS, max_hot_run_s=None), "android": replace(ANDROID, max_hot_run_s=None)}}
    result: dict[str, Any] = {}
    md = ["[SIMULATION] synthetic signed logs, shipped criteria (status: proposal => never PASS). Not device data.", ""]
    for name, gov in governors.items():
        logs = _logs(gov, key)
        v = gate_verdict(logs, crit, allow_synthetic=True, keys=keys)
        per = {n["meta"]["device_id"] + f"#{n['meta']['night_index']}": analyze_night(n, crit, keys) for n in logs}
        result[name] = {"gate": v.verdict, "devices": {d: {"verdict": r.verdict, "reasons": list(r.reasons),
                        "night_min": r.duration_min} for d, r in v.devices.items()},
                        "max_hot_run_min": {k: round(r.max_consecutive_hot_min, 1) for k, r in per.items()},
                        "throughput_drop": {k: round(r.throughput_drop, 3) for k, r in per.items()}}  # fmt: skip
        md += [f"### governor: {name} — gate {v.verdict}", "", "| device | verdict | reasons | night min/med/max | max hot run (min) |",
               "|---|---|---|---|---|"]  # fmt: skip
        for d, r in v.devices.items():
            hot = max(x for k, x in result[name]["max_hot_run_min"].items() if k.startswith(d))
            span = " / ".join(f"{x:.0f}" for x in r.duration_min) if r.duration_min else "—"
            md.append(f"| {d} | {r.verdict} | {', '.join(r.reasons) or '—'} | {span} | {hot} |")
        md.append("")
    tampered = _logs(governors["budget (ADR-0014)"], key)[0]
    tampered["samples"][5]["thermal_state"] = "nominal" if tampered["samples"][5]["thermal_state"] != "nominal" else "fair"
    caught = "unsigned_or_tampered" in analyze_night(tampered, crit, keys).failures
    result["tamper_detected"] = caught
    md.append(f"Tamper check (one sample's thermal state edited after signing): detected = {caught}")
    cfg = {"suite": "s2/soak-dryrun", "planned_tokens": PLANNED, "nights": NIGHTS, "criteria": crit.model_dump(),
           "devices": {d: {"os": o, "heat": m.heat_c_per_min_full, "tau": m.tau_min, "tps": t} for d, (o, m, t) in DEVICES.items()}}  # fmt: skip
    print(write_run(cfg, result, "\n".join(md)))
    print("\n".join(md))


if __name__ == "__main__":
    main()
