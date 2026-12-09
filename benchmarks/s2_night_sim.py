"""S2 · [SIMULATION + COMPUTED] governor sensitivity on an RC thermal model, device acceptance throughput, and
RAM/disk budget per ladder step (9.3 template, formula). Nothing here is a device measurement.

Usage: python benchmarks/s2_night_sim.py
"""

from __future__ import annotations

from dataclasses import replace

from uki.devices.ladder import QWEN3_LADDER, infer_memory_gb, train_memory_gb
from uki.lab.runio import write_run
from uki.runtime.sim import ThermalModel, required_tps, simulate_night
from uki.runtime.thermal import IOS

HEAT = (0.3, 0.8, 1.5, 2.0, 3.0)  # °C/min at full duty [ASSUMPTION]
TAU = (15.0, 30.0, 60.0, 120.0)  # min [ASSUMPTION]
NO_BUDGET = replace(IOS, max_hot_run_s=None)  # governor before ADR-0014
TRAIN_MIN = 270


def main() -> None:
    grid = []
    for h in HEAT:
        for tau in TAU:
            m = ThermalModel(heat_c_per_min_full=h, tau_min=tau)
            g, raw = simulate_night(IOS, m, TRAIN_MIN, 1.0), simulate_night(IOS, m, TRAIN_MIN, 1.0, governed=False)
            old = simulate_night(NO_BUDGET, m, TRAIN_MIN, 1.0)
            grid.append({"heat": h, "tau": tau, "token_share_vs_full": round(g.tokens / (TRAIN_MIN * 60), 3),
                         "serious_plus_min": round(g.minutes_by_state.get("serious", 0) + g.minutes_by_state.get("critical", 0), 1),
                         "critical_min": round(g.minutes_by_state.get("critical", 0), 1),
                         "peak_c": round(g.max_temp_c, 1), "peak_c_ungoverned": round(raw.max_temp_c, 1),
                         "serious_events": g.throttle_events, "max_hot_run_min": g.max_hot_run_min,
                         "max_hot_run_min_no_budget": old.max_hot_run_min,
                         "token_share_no_budget": round(old.tokens / (TRAIN_MIN * 60), 3)})  # fmt: skip
    need = {f"{t}@duty{d}": round(required_tps(t, TRAIN_MIN, d), 2) for t in (50_000, 100_000, 300_000) for d in (1.0, 0.6)}
    budget = {s.name: {"train_gb_seq512": round(train_memory_gb(s, 512), 2), "train_gb_seq256": round(train_memory_gb(s, 256), 2),
                       "infer_gb_4k": round(infer_memory_gb(s), 2), "lora_params_m": round(s.lora_params / 1e6, 2),
                       "adapter_fp16_mb": round(s.lora_params * 2 / 1e6, 1), "ckpt_mb": round(s.lora_params * 16 / 1e6, 1),
                       "disk_base_q4_gb": round(s.params * 4.5 / 8 / 1e9, 2)} for s in QWEN3_LADDER}  # fmt: skip
    cfg = {"suite": "s2/night-sim-and-budgets", "heat": HEAT, "tau": TAU, "train_min": TRAIN_MIN,
           "thermal_thresholds_c": list(ThermalModel().thresholds_c), "governor": "IOS defaults (App. B) + ADR-0014 budget vs no budget"}  # fmt: skip
    md = ["[SIMULATION] RC model, iOS governor defaults; parameters are assumptions, not device data.", "",
          "| heat °C/min | tau min | token share (budget / none) | max hot run min (budget / none) | serious+ min | critical min | peak °C (gov / ungoverned) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    md += [f"| {r['heat']} | {r['tau']} | {r['token_share_vs_full']} / {r['token_share_no_budget']} | "
           f"{r['max_hot_run_min']} / {r['max_hot_run_min_no_budget']} | {r['serious_plus_min']} | {r['critical_min']} | "
           f"{r['peak_c']} / {r['peak_c_ungoverned']} |" for r in grid]  # fmt: skip
    md += ["", "[COMPUTED] required sustained train tokens/s in 270 min:", "", "| target@duty | tok/s |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in need.items()]
    md += ["", "[COMPUTED, formula — not measured] budgets:", "", "| step | train GB s512 | s256 | infer GB 4k | adapter fp16 MB | ckpt MB | base q4 GB |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    md += [f"| {k} | {v['train_gb_seq512']} | {v['train_gb_seq256']} | {v['infer_gb_4k']} | {v['adapter_fp16_mb']} | {v['ckpt_mb']} | {v['disk_base_q4_gb']} |" for k, v in budget.items()]  # fmt: skip
    out = write_run(cfg, {"grid": grid, "required_tps": need, "budgets": budget}, "\n".join(md))
    print(out)
    print("\n".join(md))


if __name__ == "__main__":
    main()
