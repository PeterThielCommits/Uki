"""W3 · validity check: lexical overlap between hold-out targets and their nearest train target (Jaccard on words).

High overlap means hold-out NLL gains measure the generator's template bank, not personalisation.
Usage: python benchmarks/w3_overlap.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import re
import statistics

from uki.dataset.build import BuildConfig, build_dataset
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.runio import write_run
from uki.synth.personas import make_personas
from uki.synth.world import build_world


def _words(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def _jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--personas", type=int, nargs="+", default=[0, 3, 6])
    args = ap.parse_args()
    out: dict[str, dict[str, float]] = {}
    for idx in args.personas:
        p = make_personas(n=24, seed=args.seed)[idx]
        w = build_world(p, seed=args.seed, n_messages=1500)
        ctx = ImportContext(p.owner_tg_id, "synthetic")
        recs = list(import_bytes("result.json", json.dumps(w.telegram, ensure_ascii=False).encode(), ctx).records)
        recs += [r for n in w.notes for r in import_bytes(n.name, n.text.encode(), ImportContext(p.owner_tg_id, f"synthetic/{n.name}")).records]
        ds = build_dataset(recs, BuildConfig(seed=args.seed, min_tokens=2000, other_names=tuple(c.name for c in p.contacts)))

        def tgt(e):  # noqa: ANN001, ANN202
            return next(m.content for m in reversed(e.messages) if m.train)

        train = [_words(tgt(e)) for e in ds.train]
        best = [max(_jac(_words(tgt(e)), t) for t in train) for e in ds.holdout]
        out[p.pid] = {"n_holdout": len(best), "median": statistics.median(best), "mean": statistics.fmean(best),
                      "share_ge_0.5": sum(b >= 0.5 for b in best) / len(best), "share_ge_0.7": sum(b >= 0.7 for b in best) / len(best)}  # fmt: skip
    rows = ["| persona | n hold-out | median max-Jaccard | share ≥ 0.5 | share ≥ 0.7 |", "|---|---|---|---|---|"]
    rows += [f"| {k} | {v['n_holdout']} | {v['median']:.2f} | {v['share_ge_0.5']:.2f} | {v['share_ge_0.7']:.2f} |" for k, v in out.items()]
    print(write_run({"suite": "w3_overlap", "seed": args.seed, "personas": args.personas}, out, "\n".join(rows)))  # noqa: T201


if __name__ == "__main__":
    main()
