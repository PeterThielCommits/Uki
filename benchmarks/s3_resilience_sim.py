"""S3 · [SIMULATION] next-night resilience policy vs a fixed night, 30 nights × 200 seeds per scenario.

Hazard model (every parameter an [ASSUMPTION], NOT a device measurement; it explores the policy, it proves nothing
about phones and can never be evidence for Gate 2 or Gate 3):
  wall hours of a night        = steps · step_s / (3600 · duty)
  phone temperature (RC)       = T_amb + (T0 − T_amb)·e^(−t/τ) + heat·duty·τ·(1 − e^(−t/τ)), τ 30 min, heat 0.8 °C/min,
                                 T_amb jittered N(0, 1.5 °C) per night; thermal abort when it crosses 46 °C (critical)
  charger lost before the end  = 1 − exp(−unplug_per_h · wall)
  OS window exceeded           = wall > window_h
  morning battery              = min(100, start + (charge − drain · duty / 0.5) · wall)
Baseline: fixed steps and duty every night. Policy: `resilience.advise` on the night history + `battery_cap_steps`.
Usage: python benchmarks/s3_resilience_sim.py --seed 42
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
from dataclasses import dataclass
from typing import Any

from uki.lab.runio import write_run
from uki.runtime.night import PHASES
from uki.runtime.resilience import BatteryForecast, advise, apply_advice, battery_cap_steps

STEP_S, STEPS, DUTY, FLOOR = 30.0, 120, 0.5, 40.0
TAU_MIN, HEAT_C_MIN, START_C, CRIT_C = 30.0, 0.8, 30.0, 46.0


def _hot_at_h(ambient: float, duty: float) -> float:
    """Hours until the RC model crosses CRIT_C (inf if its steady state stays below)."""
    rise = HEAT_C_MIN * duty * TAU_MIN
    if ambient + rise <= CRIT_C:
        return math.inf
    frac = (CRIT_C - ambient - rise) / (START_C - ambient - rise)  # e^(-t/τ) at the crossing
    return 0.0 if frac >= 1 else -TAU_MIN * math.log(frac) / 60


@dataclass(frozen=True)
class Scenario:
    name: str
    ambient_c: float = 22.0
    unplug_per_h: float = 0.0
    window_h: float = 6.0
    start_pct: float = 80.0
    charge_pct_h: float = 25.0
    drain_pct_h: float = 12.0  # at duty 0.5


SCENARIOS = (
    Scenario("cool_room"),
    Scenario("hot_room_under_pillow", ambient_c=34.5),
    Scenario("weak_charger", start_pct=60.0, charge_pct_h=4.0, drain_pct_h=18.0),
    Scenario("flaky_charger", unplug_per_h=0.35),
    Scenario("short_os_window", window_h=1.5),
)


def _night(sc: Scenario, steps: int, duty: float, rng: random.Random) -> tuple[str | None, int, float]:
    """(abort code or None, steps done, morning battery %)."""
    if steps == 0:
        return None, 0, min(100.0, sc.start_pct + sc.charge_pct_h * 6)  # no training: the phone just charges
    wall = steps * STEP_S / (3600 * duty)
    drain = sc.drain_pct_h * duty / 0.5
    t_heat = _hot_at_h(sc.ambient_c + rng.gauss(0.0, 1.5), duty)
    t_unplug = -math.log(1 - rng.random()) / sc.unplug_per_h if sc.unplug_per_h > 0 else math.inf
    stop_at, code = min((t_heat, "E_THERMAL_CRITICAL"), (t_unplug, "E_NOT_CHARGING"), (sc.window_h, "E_OS_EXPIRED"))
    ran = min(wall, stop_at)
    charge = 0.0 if code == "E_NOT_CHARGING" and stop_at < wall else sc.charge_pct_h
    morning = min(100.0, sc.start_pct + (charge - drain) * ran)
    if stop_at >= wall:
        return None, steps, morning
    return code, int(steps * ran / wall), morning


def _run(sc: Scenario, policy: bool, nights: int, rng: random.Random) -> dict[str, float]:
    history: list[dict[str, Any]] = []
    done = thermal = flat = work = 0
    for _ in range(nights):
        steps, duty = STEPS, DUTY
        if policy:
            steps, duty = apply_advice(STEPS, DUTY, advise(history))
            drain = sc.drain_pct_h * duty / 0.5
            steps = battery_cap_steps(steps, STEP_S / duty, BatteryForecast(sc.start_pct, sc.charge_pct_h, drain, FLOOR))
        code, did, morning = _night(sc, steps, duty, rng)
        history.append({"completed": list(PHASES) if code is None else list(PHASES[:5]), "abort_reason": code})
        done += code is None and steps > 0
        thermal += code == "E_THERMAL_CRITICAL"
        flat += morning < FLOOR
        work += did
    return {"completed": done, "thermal_aborts": thermal, "flat_mornings": flat, "steps": work}


def _summary(xs: list[float]) -> dict[str, float]:
    m = statistics.fmean(xs)
    half = 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return {"mean": round(m, 3), "ci95": round(half, 3)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--nights", type=int, default=30)
    args = ap.parse_args(argv)
    out: dict[str, Any] = {}
    rows = []
    for sc in SCENARIOS:
        for arm in ("baseline", "policy"):
            runs = [_run(sc, arm == "policy", args.nights, random.Random(f"{args.seed}/{sc.name}/{s}"))  # noqa: S311
                    for s in range(args.seeds)]  # fmt: skip
            res = {k: _summary([float(r[k]) for r in runs]) for k in runs[0]}
            out[f"{sc.name}/{arm}"] = res
            rows.append(f"| {sc.name} | {arm} | " + " | ".join(f"{res[k]['mean']:.1f} ± {res[k]['ci95']:.1f}" for k in
                        ("completed", "thermal_aborts", "flat_mornings", "steps")) + " |")  # fmt: skip
    md = "\n".join([
        f"[SIMULATION] resilience policy vs fixed night: {args.nights} nights × {args.seeds} seeds per scenario; "
        "hazard model and every parameter are [ASSUMPTION] (see script docstring). Not device evidence.", "",
        "| scenario | arm | completed nights | thermal aborts | mornings < 40% battery | train steps |",
        "|---|---|---|---|---|---|", *rows,
    ])  # fmt: skip
    cfg = {"suite": "s3_resilience_sim", "seed": args.seed, "seeds": args.seeds, "nights": args.nights,
           "steps": STEPS, "duty": DUTY, "step_s": STEP_S, "floor_pct": FLOOR,
           "scenarios": [sc.__dict__ for sc in SCENARIOS]}  # fmt: skip
    print(write_run(cfg, out, md))


if __name__ == "__main__":
    main()
