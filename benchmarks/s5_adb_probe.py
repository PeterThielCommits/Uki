"""S5 · [MEASURED] a real Android phone over adb: hardware facts and an idle battery/thermal trace.

Run it on the computer the phone is plugged into (USB debugging on, the computer authorized on the phone):
    python benchmarks/s5_adb_probe.py --minutes 10 --interval 30 [--serial SERIAL] [--save-profile configs/devices/x.yaml]
    uki bench --suite s5-adb-probe -- --minutes 10

What is MEASURED: OS version, SDK, MemTotal, free space on /data, the OS thermal status, HAL CPU/skin temperatures,
battery level, temperature and charger state, sampled on a fixed grid. What is NOT: training speed, sustained ratio,
process memory budget, background GPU; they stay null (I-7). No training load runs, so the trace is an idle baseline
and not evidence for Gate 2. The adb serial is never written anywhere.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import yaml

from uki.core.errors import UkiError
from uki.devices import adb
from uki.lab.runio import write_run

SDK_KEYS = ("ro.product.manufacturer", "ro.product.model", "ro.build.version.release", "ro.build.version.sdk",
            "ro.product.cpu.abi", "ro.soc.manufacturer", "ro.soc.model", "ro.board.platform")  # fmt: skip


def _fmt(stats: dict[str, float] | None, unit: str) -> str:
    if stats is None:
        return "not reported"
    return f"{stats['min']:.1f}–{stats['max']:.1f} {unit} (median {stats['median']:.1f}, Δ {stats['delta']:+.1f})"


def render(device: dict[str, str], profile: dict[str, Any], summary: dict[str, Any], args: argparse.Namespace) -> str:
    p = profile
    lines = [
        "# S5 · adb probe of a real phone [MEASURED: hardware facts and an idle trace]",
        "",
        f"Device: **{device.get('ro.product.manufacturer', '?')} {device.get('ro.product.model', '?')}**, "
        f"Android {p['os']['version']} (SDK {device.get('ro.build.version.sdk', '?')}), "
        f"SoC {device.get('ro.soc.model') or device.get('ro.board.platform') or '?'}, ABI {device.get('ro.product.cpu.abi', '?')}.",
        "",
        "| Fact | Value |",
        "|---|---|",
        f"| device_id | `{p['device_id']}` |",
        f"| RAM (MemTotal) | {p['memory']['ram_gb']} GB |",
        f"| free on /data | {p['storage']['free_gb'] if p['storage']['free_gb'] is not None else 'not reported'} GB |",
        f"| thermal API | {p['thermal']['api']} (headroom: {p['thermal']['headroom_api']}) |",
        f"| charge / idle detect | {p['power']['charge_detect']} / {p['power']['idle_detect']} |",
        "",
        f"## Idle trace: {summary['n']} samples every {args.interval:g} s over {summary['duration_s']:.0f} s",
        "",
        "| Series | Range |",
        "|---|---|",
        f"| battery | {_fmt(summary['battery_pct'], '%')} |",
        f"| battery temperature | {_fmt(summary['battery_temp_c'], '°C')} |",
        f"| CPU temperature (HAL max) | {_fmt(summary['cpu_temp_c'], '°C')} |",
        f"| skin temperature (HAL max) | {_fmt(summary['skin_temp_c'], '°C')} |",
        f"| worst OS thermal status | {summary['worst_thermal_status'] or 'not reported'} |",
        f"| share of samples on a charger | {summary['charging_share'] if summary['charging_share'] is not None else 'not reported'} |",
        "",
        "## What this is not",
        "",
        "- No training ran: train_tps, sustained_ratio_6h, process_budget_gb and background_gpu stay null (I-7).",
        "- An idle trace is a baseline, not a night: it is **not evidence for Gate 2** (protocol 9.2 needs signed soak nights).",
        "- RAM is MemTotal as the kernel reports it, below the marketed size. The adb serial is not recorded.",
    ]
    if summary["charging_share"]:
        lines.append(f"- The phone was on a charger (USB counts) in {summary['charging_share']:.0%} of samples: the battery "
                     "Δ reflects charging, not idle drain. For a trace off the charger use wireless debugging "
                     "(`adb tcpip 5555`, `adb connect <phone-ip>`, then unplug).")  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adb", default="adb", help="adb executable (default: adb on PATH)")
    ap.add_argument("--serial", default=None, help="adb -s SERIAL when more than one phone is attached (not recorded)")
    ap.add_argument("--device-id", default=None, help="profile device_id (default: adb-<manufacturer>-<model>)")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--interval", type=float, default=30.0, help="seconds between samples")
    ap.add_argument("--save-profile", type=Path, default=None, help="also write the measured profile YAML here")
    ap.add_argument("--seed", type=int, default=42, help="accepted for `uki bench`; the probe uses no randomness")
    args = ap.parse_args()
    if not (math.isfinite(args.minutes) and args.minutes >= 0 and math.isfinite(args.interval) and args.interval > 0):
        ap.error("--minutes must be >= 0 and --interval > 0")
    n = int(args.minutes * 60 // args.interval) + 1

    try:
        run = adb.subprocess_runner(args.adb, args.serial)
        adb.ensure_device(run)
        props = adb.read_props(run)
        profile = adb.probe_profile(run, args.device_id, props)
        samples = adb.trace(run, n, args.interval)
    except UkiError as e:
        print(f"adb probe failed: {e}", file=sys.stderr)
        print("check: phone unlocked, USB debugging on, this computer authorized (`adb devices` shows `device`)",
              file=sys.stderr)  # fmt: skip
        return 2

    device = {k: props[k] for k in SDK_KEYS if props.get(k)}
    prof = profile.model_dump(mode="json")
    summary = adb.summarize(samples)
    cfg = {"suite": "s5/adb-probe", "device_id": profile.device_id, "interval_s": args.interval, "n": n}
    metrics = {"device": device, "profile": prof, "summary": summary, "samples": adb.samples_as_dicts(samples)}
    out = write_run(cfg, metrics, render(device, prof, summary, args))
    if args.save_profile is not None:
        header = "# MEASURED over adb by benchmarks/s5_adb_probe.py: hardware facts only, speeds not measured (I-7)\n"
        args.save_profile.write_text(header + yaml.safe_dump(prof, sort_keys=False, allow_unicode=True), "utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
