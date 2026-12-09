"""S2 · [SIMULATION] governor vs Gate 2 X across room temperatures, three nights per device with the budget carried
(ADR-0014 addendum 3). Shows where the shipped governor keeps every hot run ≤ X and where physics wins
(slow coolers in a hot room). RC model parameters are assumptions, not device data.

Usage: python benchmarks/s2_hot_room.py
"""

from __future__ import annotations

from typing import Any

from uki.lab.runio import write_run
from uki.runtime.sim import ThermalModel, simulate_night
from uki.runtime.thermal import IOS

AMBIENTS = (22.0, 25.0, 28.0)
HEATS = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0)
TAUS = (15.0, 30.0, 45.0, 60.0, 90.0, 120.0)
NIGHTS, MINUTES, TPS, X_MIN = 3, 270, 10.0, 10.0


def _point(amb: float, heat: float, tau: float) -> list[float]:
    runs, budget = [], None
    for _ in range(NIGHTS):
        r = simulate_night(IOS, ThermalModel(heat_c_per_min_full=heat, tau_min=tau, ambient_c=amb), MINUTES, TPS,
                           carried_budget_s=budget)  # fmt: skip
        budget = r.final_budget_s
        runs.append(r.max_hot_run_min)
    return runs


def main() -> None:
    grid: list[dict[str, Any]] = []
    for amb in AMBIENTS:
        for heat in HEATS:
            for tau in TAUS:
                runs = _point(amb, heat, tau)
                grid.append({"ambient_c": amb, "heat": heat, "tau": tau, "max_hot_run_min": runs})
    md = ["[SIMULATION] iOS governor, 3 nights per point with the budget carried; X = 10 min.", "",
          "| ambient °C | points | nights ≤ X | worst run (min) | breaches (heat, τ, night: min) |", "|---|---|---|---|---|"]  # fmt: skip
    summary = {}
    for amb in AMBIENTS:
        pts = [g for g in grid if g["ambient_c"] == amb]
        nights = [(g["heat"], g["tau"], k, x) for g in pts for k, x in enumerate(g["max_hot_run_min"])]
        bad = [n for n in nights if n[3] > X_MIN]
        worst = max(n[3] for n in nights)
        summary[str(amb)] = {"nights": len(nights), "within_x": len(nights) - len(bad), "worst_min": worst}
        text = ", ".join(f"{h}/{t:.0f}/n{k}: {x}" for h, t, k, x in bad) or "—"
        md.append(f"| {amb:.0f} | {len(pts)} | {len(nights) - len(bad)}/{len(nights)} | {worst} | {text} |")
    print(write_run({"suite": "s2/hot-room", "ambients": AMBIENTS, "heats": HEATS, "taus": TAUS, "nights": NIGHTS,
                     "minutes": MINUTES, "x_min": X_MIN}, {"summary": summary, "grid": grid}, "\n".join(md)))  # fmt: skip
    print("\n".join(md))


if __name__ == "__main__":
    main()
