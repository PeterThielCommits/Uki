"""K1 analysis: JSONL of k1_gpu_sweep.py (one file per persona) -> selection by the PREREG rule + markdown tables.

Usage: python benchmarks/k1_report.py k1_p0.jsonl k1_p3.jsonl k1_p6.jsonl [--confirm winner.jsonl control.jsonl]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from benchmarks.k1_gpu_sweep import LRS, RANKS
from uki.eval.recipe_select import confirm, recipe_stats, select


def load(paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, metas = [], []
    for p in paths:
        for line in p.read_text().splitlines():
            d = json.loads(line)
            if d["kind"] == "meta":
                metas.append(d)
                persona = d["persona"]
            else:
                rows.append({**d, "persona": persona})
    return rows, metas


def name(r: tuple[str, int, float]) -> str:
    return f"{r[0]}-r{r[1]}-lr{r[2]:g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--confirm", nargs=2, type=Path, metavar=("WINNER", "CONTROL"))
    a = ap.parse_args()
    if a.confirm:
        w, _ = load([a.confirm[0]])
        c, _ = load([a.confirm[1]])
        print(json.dumps(confirm(w, c), indent=1))
        return
    rows, metas = load(a.files)
    sel = select(rows, grid={"ranks": RANKS, "lrs": LRS})
    stats = recipe_stats(rows)
    by_recipe: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        by_recipe.setdefault((r["group"], r["rank"], r["lr"]), []).append(r)
    print("personas:", [(m["persona"], m["lang_profile"], m["n_hold"], round(m["base_style_nll"], 3)) for m in metas])
    print("\n| recipe | params | adapter MB | Δ style (mean) | general Δ% max | seed sd | steps→90% | train s | peak GB | ok |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for rec, s in sorted(stats.items(), key=lambda kv: kv[1].style):
        rs = by_recipe[rec]
        print(f"| {name(rec)} | {s.params:,} | {statistics.fmean(r['adapter_fp16_mb'] for r in rs):.1f} | {s.style:+.3f} | "
              f"{max(s.general_by_persona.values()):+.2f} | {s.seed_sd:.3f} | {s.steps_to_90} | "
              f"{statistics.fmean(r['train_s'] for r in rs):.1f} | {statistics.fmean(r['peak_gpu_gb'] or 0 for r in rs):.2f} | {'✓' if s.admissible else '✗'} |")  # fmt: skip
    print(f"\nbest admissible: {name(sel.best)}  margin {sel.margin:.3f}")
    print(f"non-inferior: {[name(r) for r in sel.non_inferior]}")
    print(f"WINNER: {name(sel.winner)}  params {sel.winner_stats.params:,}  boundary: {list(sel.boundary) or 'none'}")


if __name__ == "__main__":
    main()
