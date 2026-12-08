"""Gate 1 power simulation: P(point >= 0.70) and P(cluster-CI lower bound > 0.5) vs true win rate.

[SIMULATION] over an assumed respondent-heterogeneity model; it is NOT evidence about the product.
Usage: python benchmarks/gate1_power.py --seed 42
"""

from __future__ import annotations

import argparse

import numpy as np

from uki.eval.ab import GATE1_THRESHOLD
from uki.lab.runio import write_run

N_PAIRS = 17  # real pairs per respondent (20 - 2 controls - 1 attention)


def simulate(mu: float, n_resp: int, kappa: float, sims: int, rng: np.random.Generator, boot: int = 300) -> dict[str, float]:
    a, b = mu * kappa, (1 - mu) * kappa  # Beta(a,b): mean mu, respondent heterogeneity ~ 1/kappa
    passes = lower_ok = 0
    for _ in range(sims):
        p = rng.beta(a, b, n_resp)
        wins = rng.binomial(N_PAIRS, p)
        passes += wins.sum() / (n_resp * N_PAIRS) >= GATE1_THRESHOLD
        pr = wins / N_PAIRS
        idx = rng.integers(0, n_resp, (boot, n_resp))
        lows = np.percentile(rng.binomial(N_PAIRS, pr[idx]).sum(1) / (n_resp * N_PAIRS), 2.5)
        lower_ok += lows > 0.5
    return {"p_pass": passes / sims, "p_lower_gt_half": lower_ok / sims}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sims", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    table = {}
    for n_resp in (10, 20):
        for kappa in (4.0, 20.0):  # strong / mild between-respondent heterogeneity [ASSUMPTION]
            for mu in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9):
                table[f"n={n_resp},kappa={kappa:g},mu={mu}"] = simulate(mu, n_resp, kappa, args.sims, rng)
    cfg = {"suite": "gate1_power", "seed": args.seed, "sims": args.sims, "n_pairs": N_PAIRS}
    rows = ["| n_resp | kappa | true win rate | P(point>=0.70) | P(CI lower>0.5) |", "|---|---|---|---|---|"]
    for k, v in table.items():
        n, ka, mu = (s.split("=")[1] for s in k.split(","))
        rows.append(f"| {n} | {ka} | {mu} | {v['p_pass']:.3f} | {v['p_lower_gt_half']:.3f} |")
    out = write_run(cfg, {"table": table}, "\n".join(rows))
    print(out)  # noqa: T201


if __name__ == "__main__":
    main()
