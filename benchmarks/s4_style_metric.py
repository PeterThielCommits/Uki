"""S4 · does the style metric tell authors apart? (ADR-0030) Synthetic personas, no model, seconds on CPU.

For each of 24 synthetic personas the owner's own Telegram messages are the "author" and the other personas' messages
are the foreign text. Leave-one-out AUC of the topic-free style model (`eval.style_metric`), the same model with the
owner's 30 most frequent words kept (`owner_k=30`: habits plus vocabulary), and the raw character 3-gram cosine of
`eval.before_after` that they replace, per persona and on average. Also the share of personas where the metric is
trustworthy by its own rule (CI of the AUC above chance). Removing the topic costs discrimination whenever authors
differ mainly by what they write about, as these personas do: that cost is measured here, not assumed.

[SYNTHETIC] Persona text is template-generated and far more regular than a person (R17): this is a sanity check that
the metric works where the answer is known, not evidence that it works on a real owner; that is measured by the
validity AUC of the real-export bench (`uki bench --suite style-cv`), which can come out at chance.
Usage: python benchmarks/s4_style_metric.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from typing import Any

from uki.core.seeds import seed_everything
from uki.eval.style_metric import loo_auc, raw_closeness
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.runio import write_run
from uki.synth.personas import make_personas
from uki.synth.world import build_world


def owner_texts(persona: Any, seed: int, n_messages: int) -> list[str]:
    world = build_world(persona, seed=seed, n_messages=n_messages)
    raw = json.dumps(world.telegram, ensure_ascii=False).encode()
    res = import_bytes("result.json", raw, ImportContext(persona.owner_tg_id, "inbox/result.json"))
    return [r.text for r in res.records if r.author.role == "user"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--personas", type=int, default=24)
    ap.add_argument("--own", type=int, default=12, help="owner messages per persona (a real export gives about this many)")
    ap.add_argument("--foreign", type=int, default=24, help="other personas' messages per persona")
    args = ap.parse_args(argv)
    seed_everything(args.seed)
    rng = random.Random(args.seed)  # noqa: S311 - sampling, not security
    personas = make_personas(args.personas, args.seed)
    texts = [owner_texts(p, args.seed, 400) for p in personas]
    rows: list[dict[str, Any]] = []
    for i, own in enumerate(texts):
        mine = rng.sample(own, min(args.own, len(own)))
        foreign = rng.sample([t for j, ts in enumerate(texts) if j != i for t in ts], args.foreign)
        style = loo_auc(mine, foreign, seed=args.seed, n_boot=500)
        vocab = loo_auc(mine, foreign, owner_k=30, seed=args.seed, n_boot=500)
        raw = loo_auc(mine, foreign, score=raw_closeness, seed=args.seed, n_boot=500)
        rows.append({"persona": i, "style_auc": round(style["auc"], 3), "style_ci_lo": round(style["ci_lo"], 3),
                     "vocab_auc": round(vocab["auc"], 3), "vocab_ci_lo": round(vocab["ci_lo"], 3),
                     "raw_auc": round(raw["auc"], 3), "raw_ci_lo": round(raw["ci_lo"], 3)})  # fmt: skip

    def mean(k: str) -> float:
        return float(round(statistics.fmean(r[k] for r in rows), 3))

    def share(k: str) -> float:
        return float(round(sum(r[k] > 0.5 for r in rows) / len(rows), 3))

    metrics = {"personas": len(rows), "own_per_persona": args.own, "foreign_per_persona": args.foreign,
               "style_auc_mean": mean("style_auc"), "vocab_auc_mean": mean("vocab_auc"), "raw_auc_mean": mean("raw_auc"),
               "style_trusted_share": share("style_ci_lo"), "vocab_trusted_share": share("vocab_ci_lo"),
               "raw_trusted_share": share("raw_ci_lo"),
               "style_auc_min": min(r["style_auc"] for r in rows), "vocab_auc_min": min(r["vocab_auc"] for r in rows),
               "raw_auc_min": min(r["raw_auc"] for r in rows),
               "rows": rows}  # fmt: skip
    md = (f"[SYNTHETIC] style-metric validity on {len(rows)} personas ({args.own} own vs {args.foreign} foreign messages each). "
          f"Leave-one-out AUC (0.5 = chance): topic-free style model mean {metrics['style_auc_mean']} (min {metrics['style_auc_min']}), "
          f"style model + the owner's 30 frequent words mean {metrics['vocab_auc_mean']} (min {metrics['vocab_auc_min']}), "
          f"raw 3-gram cosine mean {metrics['raw_auc_mean']} (min {metrics['raw_auc_min']}). Personas where the CI stays above chance: "
          f"style {metrics['style_trusted_share']}, style+vocabulary {metrics['vocab_trusted_share']}, raw {metrics['raw_trusted_share']}. "
          "Template text is far more regular than a person (R17).")
    print(write_run({"suite": "s4_style_metric", "seed": args.seed, "personas": args.personas, "own": args.own,
                     "foreign": args.foreign}, metrics, md))  # fmt: skip


if __name__ == "__main__":
    main()
