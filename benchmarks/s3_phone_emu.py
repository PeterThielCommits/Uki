"""S3 · [EMULATED] the night on a phone-class device: memory under a hard budget, device slowdown, heat, charger, battery.

What is MEASURED here: the peak memory of a real Qwen3-0.6B (LoRA training steps, short generation) in child
processes under a kernel-enforced budget (cgroup), and the lab minutes of a real night read from a committed run.
What is ASSUMED: the device slowdown (a sweep: no phone was timed), the RC heating model, the charger and battery
rates (same hazard model as s3-resilience-sim). Nothing here is a phone measurement, and none of it is evidence for Gate 2.

Usage: python benchmarks/s3_phone_emu.py --seed 42 --lab-run 20261211-42c8ec9-0d8eda   (--no-memory: loop only)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from uki.devices.emu_loop import DeviceWork, run_nights
from uki.devices.emulator import Environment, ThermalRC, fit_grid, max_slowdown
from uki.devices.ladder import QWEN3_LADDER
from uki.devices.ladder import train_memory_gb as formula_gb
from uki.lab.cgroup import cgroup_available, run_limited
from uki.lab.runio import write_run

ROOT = Path(__file__).resolve().parents[1]
GB = 1e9
SEQ = 128
LOOP_TABLES = (
    ("completed", "nights completed"),
    ("thermal_aborts", "stopped at the critical temperature"),
    ("window_aborts", "cut off by the OS window"),
    ("flat_mornings", "mornings below the battery floor"),
)
BUDGETS = (1.5, 2.0, 2.5, 3.0)  # GB an app may hold on a 4 GB phone: [ASSUMPTION], swept, never a single claim
MEM_CONFIGS = (("infer/bf16", "infer", "bf16", 1), ("infer/fp32", "infer", "fp32", 1),
               ("train/bf16/b1", "train", "bf16", 1), ("train/bf16/b4", "train", "bf16", 4),
               ("train/fp32/b1", "train", "fp32", 1), ("train/fp32/b4", "train", "fp32", 4))  # fmt: skip
SCENARIOS = (
    ("cool_room", Environment()),
    ("hot_room_under_pillow", Environment(ambient_c=34.5)),
    ("weak_charger", Environment(start_pct=60.0, charge_pct_h=4.0, drain_pct_h=18.0)),
    ("flaky_charger", Environment(unplug_per_h=0.35)),
    ("short_os_window", Environment(window_h=1.5)),
)


def probe(name: str, mode: str, dtype: str, batch: int, cap_gb: float) -> dict[str, Any]:
    argv = [sys.executable, "-m", "uki.lab.phone_probe", "--mode", mode, "--dtype", dtype, "--batch", str(batch),
            "--seq", str(SEQ)]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONHASHSEED": "42"}
    r = run_limited(argv, int(cap_gb * GB), env=env, cwd=ROOT)
    line = next((x for x in reversed(r.stdout.splitlines()) if x.startswith("PROBE ")), None)
    row: dict[str, Any] = {"name": name, "oom_killed": r.oom_killed, "returncode": r.returncode,
                           "cgroup_peak_gb": None if r.peak_bytes is None else round(r.peak_bytes / GB, 3)}  # fmt: skip
    if line is not None and r.returncode == 0:
        data = json.loads(line[len("PROBE "):])
        row |= {"status": "measured", "peak_gb": round(data["peak_rss"] / GB, 3),
                "after_load_gb": round(data["rss_after_load"] / GB, 3), **{k: data[k] for k in ("step_s", "generate_s") if k in data}}  # fmt: skip
    elif r.oom_killed:
        row |= {"status": "killed_at_cap", "peak_gb": cap_gb}  # a lower bound: it needed more than the cap
    else:
        row |= {"status": "failed", "error": r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else ""}
    return row


def memory_part(cap_gb: float) -> dict[str, Any]:
    if not cgroup_available():
        return {"status": "NOT_MEASURED", "reason": "memory cgroup v1 is not writable on this machine"}
    rows = [probe(*c, cap_gb) for c in MEM_CONFIGS]
    peaks = {r["name"]: r["peak_gb"] if r["status"] in ("measured", "killed_at_cap") else None for r in rows}
    step = QWEN3_LADDER[-1]
    formula = {}
    for r in rows:
        if r["name"].startswith("train/") and r["name"].endswith("/b1") and r["status"] == "measured":
            bits = 16 if "bf16" in r["name"] else 32
            pred = formula_gb(step, SEQ, weight_bits=bits)
            formula[r["name"]] = {"predicted_gb": round(pred, 3), "measured_gb": r["peak_gb"],
                                  "measured_over_predicted": round(r["peak_gb"] / pred, 2)}  # fmt: skip
    return {"status": "MEASURED", "cap_gb": cap_gb, "seq": SEQ, "rows": rows, "fit": fit_grid(peaks, BUDGETS),
            "formula_vs_measured": formula}


def lab_work(lab_run: str) -> dict[str, float]:
    m = json.loads((ROOT / "reports" / lab_run / "metrics.json").read_text(encoding="utf-8"))
    ph, steps = m["report"]["phases_min"], m["report"]["counts"]["trained_steps"]
    per_scale = ph["GUARD"] / max(1, len(m["guard_by_scale"]))
    return {"train_min": ph["TRAIN"], "steps": steps, "guard_per_scale_min": per_scale, "step_min": ph["TRAIN"] / steps}


def _ci(xs: list[float]) -> dict[str, float]:
    half = 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return {"mean": round(statistics.fmean(xs), 3), "ci95": round(half, 3)}


def loop_part(lab: dict[str, float], slowdowns: list[float], seeds: int, nights: int, seed: int) -> dict[str, Any]:
    rc, out = ThermalRC(), {}
    for sc_name, env in SCENARIOS:
        for s in slowdowns:
            for scales in (1, 3):
                work = DeviceWork(step_min=lab["step_min"] * s, guard_min=lab["guard_per_scale_min"] * scales * s,
                                  steps=int(lab["steps"]))  # fmt: skip
                for arm in ("baseline", "policy"):
                    runs = [run_nights(env, work, rc, nights, random.Random(f"{seed}/{sc_name}/{s}/{scales}/{i}"),  # noqa: S311
                                       policy=arm == "policy") for i in range(seeds)]  # fmt: skip
                    out[f"{sc_name}/x{s:g}/g{scales}/{arm}"] = {
                        "completed": _ci([r.completed for r in runs]), "thermal_aborts": _ci([r.thermal_aborts for r in runs]),
                        "window_aborts": _ci([r.window_aborts for r in runs]), "flat_mornings": _ci([r.flat_mornings for r in runs]),
                        "mean_wall_h": _ci([r.mean_wall_h for r in runs]), "max_peak_c": round(max(r.max_peak_c for r in runs), 2)}  # fmt: skip
    return out


def render(mem: dict[str, Any], lab: dict[str, float], lab_run: str, slowdowns: list[float], loop: dict[str, Any],
           nights: int, seeds: int) -> str:  # fmt: skip
    md = ["[EMULATED] a night on a 4 GB phone-class device. Measured: peak memory of a real model run in a kernel-capped cgroup "
          f"and the lab minutes of run {lab_run}. Assumed: the device slowdown (swept), heating, charger, battery. "
          "No phone was timed; this is not evidence for Gate 2.", ""]
    if mem["status"] == "MEASURED":
        md += [f"## Memory, Qwen3-0.6B, seq {mem['seq']}, kernel cap {mem['cap_gb']} GB (peak RSS, GB)", "",
               "| config | status | after load | peak RSS | charged to cap | " + " | ".join(f"budget {b}" for b in BUDGETS) + " |",
               "|---|---|---|---|---|" + "---|" * len(BUDGETS)]  # fmt: skip
        for r in mem["rows"]:
            fits = mem["fit"][r["name"]]
            peak = f"≥ {r['peak_gb']}" if r["status"] == "killed_at_cap" else r.get("peak_gb", "—")
            charged = r.get("cgroup_peak_gb")
            md.append(f"| {r['name']} | {r['status']} | {r.get('after_load_gb', '—')} | {peak} | {'—' if charged is None else charged} | "
                      + " | ".join(fits[str(b)] for b in BUDGETS) + " |")  # fmt: skip
        md += ["", "Peak RSS counts everything the process touched, including weights mapped from the warm file cache; the cap charges only "
                   "memory newly allocated inside the cgroup, so a row can show a peak above the cap and still survive. The fit uses peak RSS "
                   "(the conservative reading); a `killed_at_cap` row needed more than the cap even by the kernel's count.",
               "", "Formula of `devices/ladder.py` (q4 weights swapped for the measured precision) against the measurement, batch 1:", ""]
        md += [f"- {k}: predicted {v['predicted_gb']} GB, measured {v['measured_gb']} GB (×{v['measured_over_predicted']})"
               for k, v in mem["formula_vs_measured"].items()] or ["- no batch-1 training probe measured"]
    else:
        md += [f"## Memory: NOT MEASURED — {mem['reason']}"]
    md += ["", "## Where the 6-hour window breaks (computed, before heat, charger and battery)", "",
           f"Lab workload (`{lab_run}`): training {lab['train_min']:.2f} min for {int(lab['steps'])} steps, Guard "
           f"{lab['guard_per_scale_min']:.2f} min per adapter scale.", "",
           "| Guard scales | lab busy min | max slowdown, duty 0.5 | max slowdown, duty 1.0 |", "|---|---|---|---|"]  # fmt: skip
    for scales in (1, 3):
        busy = lab["train_min"] + lab["guard_per_scale_min"] * scales
        md.append(f"| {scales} | {busy:.1f} | ×{max_slowdown(busy, 360, 0.5):.1f} | ×{max_slowdown(busy, 360, 1.0):.1f} |")
    for scales in (3, 1):
        for metric, title in LOOP_TABLES:
            md += ["", f"## Closed loop, {nights} nights × {seeds} seeds, Guard with {scales} scale(s): {title} (baseline → policy)", "",
                   "| scenario | " + " | ".join(f"slowdown ×{s:g}" for s in slowdowns) + " |", "|---|" + "---|" * len(slowdowns)]  # fmt: skip
            for sc_name, _ in SCENARIOS:
                cells = []
                for s in slowdowns:
                    b, p = (loop[f"{sc_name}/x{s:g}/g{scales}/{a}"][metric]["mean"] for a in ("baseline", "policy"))
                    cells.append(f"{b:.1f} → {p:.1f}")
                md.append(f"| {sc_name} | " + " | ".join(cells) + " |")
    return "\n".join(md)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lab-run", default="20261211-42c8ec9-0d8eda")
    ap.add_argument("--cap-gb", type=float, default=5.0, help="kernel cap while measuring true peaks")
    ap.add_argument("--slowdowns", default="2,5,10,20,40")
    ap.add_argument("--nights", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args(argv)
    slowdowns = [float(x) for x in args.slowdowns.split(",")]
    mem = {"status": "NOT_MEASURED", "reason": "skipped with --no-memory"} if args.no_memory else memory_part(args.cap_gb)
    lab = lab_work(args.lab_run)
    loop = loop_part(lab, slowdowns, args.seeds, args.nights, args.seed)
    break_even = {f"g{g}/duty{d}": round(max_slowdown(lab["train_min"] + lab["guard_per_scale_min"] * g, 360, d), 2)
                  for g in (1, 3) for d in (0.5, 1.0)}  # fmt: skip
    metrics = {"memory": mem, "lab": lab, "break_even_slowdown_6h": break_even, "loop": loop}
    cfg = {"suite": "s3_phone_emu", "seed": args.seed, "lab_run": args.lab_run, "cap_gb": args.cap_gb, "slowdowns": slowdowns,
           "nights": args.nights, "seeds": args.seeds, "no_memory": args.no_memory, "budgets_gb": list(BUDGETS)}  # fmt: skip
    print(write_run(cfg, metrics, render(mem, lab, args.lab_run, slowdowns, loop, args.nights, args.seeds)))


if __name__ == "__main__":
    main()
