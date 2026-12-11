"""Gate 3 · analyze the beta event log under the pre-registration (docs/ml/PREREG-GATE3.md).

Usage: python benchmarks/gate3_analyze.py --events data/beta/events.jsonl --observed data/beta/observed.json
  events.jsonl  one beta_event.v1 object per line (counts only)
  observed.json {tester: full days since install at the cutoff}
No log (current state: no beta yet) => NOT_MEASURED. `--dry-run` analyses a synthetic cohort only to exercise the
pipeline; its numbers are [SIMULATION] and are never Gate 3 evidence.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from uki.eval.gate3 import Event, Gate3Result, analyze, parse_events
from uki.lab.runio import write_run


def synthetic(seed: int, n: int = 120, p_back: float = 0.42) -> tuple[list[Event], dict[str, int]]:
    rng = random.Random(seed)  # noqa: S311 - simulation only
    ev: list[Event] = []
    for _ in range(n):
        t = f"t_{rng.getrandbits(64):016x}"
        ev += [Event(t, 0, "install"), Event(t, 0, "open"), Event(t, 0, "import")]
        ev += [Event(t, d, "open") for d in range(1, 7) if rng.random() < 0.5]
        if rng.random() < 0.6:
            ev.append(Event(t, rng.randrange(1, 7), "night_completed"))
        if rng.random() < p_back:
            ev.append(Event(t, rng.randrange(7, 14), "open"))
    return ev, {e.tester: 14 + i % 7 for i, e in enumerate(ev)}


def render(r: Gate3Result, label: str) -> str:
    ci = f"[{r.ci95[0]:.3f}; {r.ci95[1]:.3f}]" if r.ci95 else "—"
    rate = f"{r.rate:.3f}" if r.rate is not None else "—"
    seg = ", ".join(f"{k}: {a}/{b}" for k, (a, b) in r.by_night.items())
    return "\n".join([
        f"{label} Gate 3 recommendation: **{r.recommendation}** (a recommendation, not a signature).", "",
        f"Eligible testers {r.eligible}, returned in week 2 {r.returned_week2}, rate {rate}, Wilson 95% CI {ci}, "
        f"borderline {r.borderline}.", "",
        f"Funnel: {json.dumps(dict(r.funnel))}", f"Exploratory (not pre-registered as a decision): {seg or '—'}",
    ])  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path, default=Path("data/beta/events.jsonl"))
    ap.add_argument("--observed", type=Path, default=Path("data/beta/observed.json"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.dry_run:
        events, observed = synthetic(args.seed)
        label = "[SIMULATION] dry run on a synthetic cohort, NOT beta data."
    elif args.events.is_file() and args.observed.is_file():
        lines = args.events.read_text(encoding="utf-8").splitlines()
        events = list(parse_events(json.loads(x) for x in lines if x.strip()))
        observed = json.loads(args.observed.read_text(encoding="utf-8"))
        label = "[MEASURED] beta event log."
    else:
        events, observed, label = [], {}, "[NOT MEASURED] no beta event log (no beta has run)."
    res = analyze(events, observed)
    cfg = {"suite": "gate3_analyze", "dry_run": args.dry_run, "seed": args.seed}
    print(write_run(cfg, asdict(res), render(res, label)))


if __name__ == "__main__":
    main()
