"""M3 · PII detector P/R on the synthetic labeled corpus + planted canaries in persona worlds."""

from __future__ import annotations

import argparse
import json

from uki.core.seeds import seed_everything
from uki.eval.pii_metrics import aggregate, evaluate
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.runio import write_run
from uki.pii.detect import detect_spans
from uki.synth.personas import make_personas
from uki.synth.pii_corpus import build_corpus
from uki.synth.pii_corpus_translit import build_translit_corpus
from uki.synth.world import build_world


def planted(seed: int) -> dict:
    total = covered = 0
    misses: dict[str, int] = {}
    for p in make_personas(24, seed):
        w = build_world(p, seed=seed, n_messages=600)
        names = tuple(c.name for c in p.contacts)
        res = import_bytes(
            "result.json", json.dumps(w.telegram, ensure_ascii=False).encode(), ImportContext(p.owner_tg_id, p.pid)
        )
        texts = {r.source.loc["message"]: r.text for r in res.records}
        for lab in w.pii_labels:
            text = texts[lab.message_id]
            spans = detect_spans(text, known_names=names)
            start = text.find(lab.value)
            hit = start >= 0 and any(s.start <= start and s.end >= start + len(lab.value) for s in spans)
            total += 1
            covered += hit
            if not hit:
                misses[lab.type] = misses.get(lab.type, 0) + 1
    return {
        "planted": total,
        "covered": covered,
        "leak_recall": round(covered / max(total, 1), 5),
        "misses_by_type": misses,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_everything(args.seed)
    res = evaluate(build_corpus(seed=args.seed))
    tr = evaluate(build_translit_corpus(seed=args.seed))  # separate corpus: the original numbers stay comparable
    metrics = {"corpus": res, "positive_by_type": aggregate(res["cells"], "positive"),
               "adversarial_by_type": aggregate(res["cells"], "adversarial"), "worlds": planted(args.seed),
               "translit": {"corpus": tr, "positive_by_type": aggregate(tr["cells"], "positive"),
                            "adversarial_by_type": aggregate(tr["cells"], "adversarial")}}  # fmt: skip
    rows = ["| type | positive leak-recall (n, 95% low) | adversarial leak-recall (n, 95% low) |", "|---|---|---|"]
    for t, v in metrics["positive_by_type"].items():
        a = metrics["adversarial_by_type"].get(t)
        adv = f"{a['leak_recall']:.4f} ({a['n']}, {a['ci95_low']:.4f})" if a else "—"
        rows.append(f"| {t} | {v['leak_recall']:.4f} ({v['n']}, {v['ci95_low']:.4f}) | {adv} |")
    persons = {k: v for k, v in res["cells"].items() if k.startswith("person")}
    md = "\n".join(rows) + f"\n\nprecision={res['precision']} negative_fp_item_rate={res['negative_fp_item_rate']}\n"
    md += f"\npersons: {json.dumps(persons, ensure_ascii=False)}\n\nworlds: {json.dumps(metrics['worlds'])}\n"
    md += "\n### Typed in Latin (ru/kk keyboard translit, separate corpus)\n\n| type | positive | adversarial |\n|---|---|---|\n"
    for t, v in metrics["translit"]["positive_by_type"].items():
        a = metrics["translit"]["adversarial_by_type"].get(t)
        adv = f"{a['leak_recall']:.4f} ({a['n']}, {a['ci95_low']:.4f})" if a else "—"
        md += f"| {t} | {v['leak_recall']:.4f} ({v['n']}, {v['ci95_low']:.4f}) | {adv} |\n"
    md += f"\nprecision={tr['precision']} negative_fp_item_rate={tr['negative_fp_item_rate']}\n"
    cfg = {"suite": "pii", "seed": args.seed, "detector": "pii-rules-v1", "corpus": "synth/pii_corpus n_per_cell=1500",
           "translit_corpus": "synth/pii_corpus_translit n_per_cell=600 n_adv=600 n_neg=2000"}  # fmt: skip
    out = write_run(cfg, metrics, md)
    print(out)
    print(md)


if __name__ == "__main__":
    main()
