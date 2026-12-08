"""M2 · language/script ID accuracy on real public text (Belebele FLORES passages) and derived variants.

Variants: ru, kk-Cyrl (real); kk-Latn2021 and kk-translit (derived from the real kk text by deterministic
transliteration: label noise 0, but the distribution is synthetic); mixed (kk + ru sentence joined).
Usage: python benchmarks/m2_langid.py --seed 42 --n 300
"""

from __future__ import annotations

import argparse
import random
import re

from uki.eval.stats import wilson
from uki.lab.data import belebele
from uki.lab.runio import write_run
from uki.lab.tokenization import informal_translit
from uki.lang.langid import detect
from uki.lang.translit import cyrl_to_latn

_SENT = re.compile(r"(?<=[.!?…])\s+")
EXPECT = {"ru": ("ru", "cyrl"), "kk-Cyrl": ("kk", "cyrl"), "kk-Latn2021": ("kk", "latn"), "kk-translit": ("kk", None), "mixed": ("mixed", None)}


def sentences(lang: str, n: int, seed: int) -> list[str]:
    out = [s.strip() for row in belebele(lang) for s in _SENT.split(row["flores_passage"]) if len(s.split()) >= 6]
    return random.Random(seed).sample(sorted(set(out)), n)  # noqa: S311


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    ru, kk = sentences("rus_Cyrl", args.n, args.seed), sentences("kaz_Cyrl", args.n, args.seed + 1)
    data = {"ru": ru, "kk-Cyrl": kk, "kk-Latn2021": [cyrl_to_latn(t) for t in kk], "kk-translit": [informal_translit(t) for t in kk],
            "mixed": [f"{a} {b}" for a, b in zip(kk, ru, strict=True)]}  # fmt: skip
    metrics: dict[str, dict] = {}
    for name, texts in data.items():
        prim, script = EXPECT[name]
        res = [detect(t) for t in texts]
        ok_p = sum(r.primary == prim for r in res)
        ok_s = sum(r.script == script for r in res) if script else None
        confusions: dict[str, int] = {}
        for r in res:
            if r.primary != prim:
                confusions[r.primary] = confusions.get(r.primary, 0) + 1
        metrics[name] = {"n": len(texts), "primary_acc": ok_p / len(texts), "primary_ci95": wilson(ok_p, len(texts)),
                         "script_acc": None if ok_s is None else ok_s / len(texts), "primary_confusions": confusions}  # fmt: skip
    rows = ["| variant | n | primary acc (95% CI) | script acc | errors → |", "|---|---|---|---|---|"]
    for k, v in metrics.items():
        lo, hi = v["primary_ci95"]
        sc = "—" if v["script_acc"] is None else f"{v['script_acc']:.3f}"
        rows.append(f"| {k} | {v['n']} | {v['primary_acc']:.3f} [{lo:.3f}, {hi:.3f}] | {sc} | {v['primary_confusions']} |")
    print(write_run({"suite": "m2/langid", "seed": args.seed, "n": args.n}, metrics, "\n".join(rows)))  # noqa: T201


if __name__ == "__main__":
    main()
