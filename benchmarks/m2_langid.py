"""M2 · language/script ID accuracy on real public text (Belebele FLORES passages) and derived variants.

Variants: ru, kk-Cyrl (real); kk-Latn2021 and kk-translit (derived from the real kk text by deterministic
transliteration: label noise 0, but the distribution is synthetic); mixed (kk + ru sentence joined).
Controls (added 2026-12-10, pre-registered before any detector change): ru-translit (real ru text, informal
romanisation) and en (real English passages, expected "other"). They catch a detector that buys kk-translit accuracy
by calling every Latin text Kazakh.
--split test (default) samples exactly the sentences of the original benchmark; --split dev samples only from
sentences outside the test sample, for tuning (the test split is never used to tune).
Variants added 2026-12-12 before the detector change of ADR-0033: kk-keyboard (the kk text on a Russian keyboard,
і → ы, `ru_keyboard_kk`), and short controls of three words each (ru-short, kk-keyboard-short): chat messages are
short (median 16 characters in a real class chat), and a short Russian fragment must stay Russian.
Usage: python benchmarks/m2_langid.py --seed 42 --n 300 [--split dev]
"""

from __future__ import annotations

import argparse
import random
import re

from uki.eval.stats import wilson
from uki.lab.data import belebele
from uki.lab.runio import write_run
from uki.lab.tokenization import informal_translit, ru_informal_translit, ru_keyboard_kk
from uki.lang.langid import detect
from uki.lang.translit import cyrl_to_latn

_SENT = re.compile(r"(?<=[.!?…])\s+")
EXPECT = {"ru": ("ru", "cyrl"), "kk-Cyrl": ("kk", "cyrl"), "kk-Latn2021": ("kk", "latn"), "kk-translit": ("kk", None), "mixed": ("mixed", None),
          "ru-translit": ("ru", "translit"), "en": ("other", "latn"), "kk-keyboard": ("kk", "cyrl"),
          "ru-short": ("ru", "cyrl"), "kk-keyboard-short": ("kk", "cyrl")}  # fmt: skip


def _pool(lang: str) -> list[str]:
    return sorted({s.strip() for row in belebele(lang) for s in _SENT.split(row["flores_passage"]) if len(s.split()) >= 6})


def sentences(lang: str, n: int, seed: int, split: str = "test") -> list[str]:
    pool = _pool(lang)
    test = random.Random(seed).sample(pool, n)  # noqa: S311 - the original benchmark's sample, unchanged
    if split == "test":
        return test
    rest = sorted(set(pool) - set(test))
    return random.Random(seed + 1000).sample(rest, min(n, len(rest)))  # noqa: S311


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--split", choices=("test", "dev"), default="test")
    args = ap.parse_args()
    ru, kk = sentences("rus_Cyrl", args.n, args.seed, args.split), sentences("kaz_Cyrl", args.n, args.seed + 1, args.split)
    en = sentences("eng_Latn", args.n, args.seed + 2, args.split)
    data = {"ru": ru, "kk-Cyrl": kk, "kk-Latn2021": [cyrl_to_latn(t) for t in kk], "kk-translit": [informal_translit(t) for t in kk],
            "mixed": [f"{a} {b}" for a, b in zip(kk, ru, strict=True)],
            "ru-translit": [ru_informal_translit(t) for t in ru], "en": en,
            "kk-keyboard": [ru_keyboard_kk(t) for t in kk], "ru-short": [" ".join(t.split()[:3]) for t in ru],
            "kk-keyboard-short": [" ".join(ru_keyboard_kk(t).split()[:3]) for t in kk]}  # fmt: skip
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
    print(write_run({"suite": "m2/langid", "seed": args.seed, "n": args.n, "split": args.split}, metrics, "\n".join(rows)))  # noqa: T201


if __name__ == "__main__":
    main()
