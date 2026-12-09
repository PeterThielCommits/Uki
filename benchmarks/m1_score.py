"""M1 · partial Appendix-G scoring on the axes that WERE measured, with weight sensitivity.

Axes with a measurement: KZ quality, RU quality (Belebele acc_norm, n=100), Q4 weight size (formula from the
parameter count read on load) and licence zone. NOT included (no measurement on this hardware): JSON/instruction
quality, LoRA trainability beyond 0.6B, device speed/RAM, on-device ecosystem. Renormalised weights.
Usage: python benchmarks/m1_score.py --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from uki.lab.candidates import CANDIDATES
from uki.lab.runio import REPORTS, write_run

BASE_WEIGHTS = {"kz": 0.25, "ru": 0.15, "mem": 0.15, "license": 0.15}  # [PROPOSAL] from section 6.1, renormalised
SUITE = "base-select/belebele-ll"


def _latest_runs() -> dict[str, dict]:
    import json

    out: dict[str, tuple[float, dict]] = {}
    for d in sorted(Path(REPORTS).glob("*/")):
        cfg_p, met_p = d / "config.yaml", d / "metrics.json"
        if not (cfg_p.exists() and met_p.exists()):
            continue
        cfg = yaml.safe_load(cfg_p.read_text())
        if cfg.get("suite") == SUITE:
            m = json.loads(met_p.read_text())
            if out.get(cfg["model"], (0.0, {}))[0] <= met_p.stat().st_mtime:
                out[cfg["model"]] = (met_p.stat().st_mtime, {**m, "run_id": d.name})
    return {k: v[1] for k, v in out.items()}


def _minmax(xs: dict[str, float], higher_better: bool = True) -> dict[str, float]:
    lo, hi = min(xs.values()), max(xs.values())
    if hi == lo:
        return dict.fromkeys(xs, 0.5)  # no spread: the axis does not separate the models (a constant, not a win)
    return {k: ((v - lo) if higher_better else (hi - v)) / (hi - lo) for k, v in xs.items()}


def license_axis(zone: dict[str, str]) -> dict[str, float]:
    """Absolute credit: green = 1, anything else = 0. Min-max would hand 1.0 to every model when none is green."""
    return {m: 1.0 if z == "green" else 0.0 for m, z in zone.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=20000)
    args = ap.parse_args()
    runs = _latest_runs()
    zone = {c.model_id: c.license_zone for c in CANDIDATES}
    models = sorted(runs)
    kz = {m: runs[m]["kaz_Cyrl"]["acc_norm"] for m in models}
    ru = {m: runs[m]["rus_Cyrl"]["acc_norm"] for m in models}
    mem = {m: runs[m]["q4_weight_gb_est"] for m in models}
    lic = license_axis({m: zone[m] for m in models})
    norm = {"kz": _minmax(kz), "ru": _minmax(ru), "mem": _minmax(mem, higher_better=False), "license": lic}
    w0 = np.array(list(BASE_WEIGHTS.values())) / sum(BASE_WEIGHTS.values())
    base_score = {m: float(sum(w0[i] * norm[a][m] for i, a in enumerate(BASE_WEIGHTS))) for m in models}
    rng = np.random.default_rng(args.seed)
    ws = rng.dirichlet(w0 * 20, args.draws)  # weights perturbed around the proposal
    mat = np.array([[norm[a][m] for a in BASE_WEIGHTS] for m in models])
    wins = np.bincount((ws @ mat.T).argmax(1), minlength=len(models)) / args.draws
    metrics = {"models": models, "run_ids": {m: runs[m]["run_id"] for m in models}, "kz_acc_norm": kz, "ru_acc_norm": ru,
               "q4_weight_gb_est": mem, "base_score": base_score, "p_top_under_weight_noise": dict(zip(models, wins.tolist(), strict=True))}  # fmt: skip
    rows = ["| model | KZ acc_norm | RU acc_norm | Q4 GB (est.) | licence | partial score | P(top) under weight noise |", "|---|---|---|---|---|---|---|"]
    rows += [f"| {m} | {kz[m]:.2f} | {ru[m]:.2f} | {mem[m]:.2f} | {zone[m]} | {base_score[m]:.3f} | {wins[i]:.2f} |" for i, m in enumerate(models)]
    print(write_run({"suite": "base-select/score", "seed": args.seed, "weights": BASE_WEIGHTS, "draws": args.draws}, metrics, "\n".join(rows)))  # noqa: T201


if __name__ == "__main__":
    main()
