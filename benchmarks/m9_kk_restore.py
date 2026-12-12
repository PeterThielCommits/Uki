"""M9 · [LAB] restoring Kazakh letters in text typed without them (ADR-0034): word accuracy, no retrieval.

Questions are typed three ways, as real users do (ADR-0033): `kk_keyboard` (all Kazakh letters folded, і → и),
`kk_keyboard_ru` (і → ы, as the real class chat types it) and `kk_translit` (keyboard translit read back into Cyrillic by
`informal_latn_to_cyrl`). The restorer is trained on passages only, never on the questions. Settings:
- belebele: trained on the 488 Kazakh Belebele passages, questions of one half (`--split dev|test`, by gold passage);
- kazrag_cross: trained on Belebele passages, the native Kaz-RAG questions of the same half (by query id) — another
  domain and author;
- kazrag: trained on the 8 370 Kaz-RAG Wikipedia passages, the same Kaz-RAG questions.
Ablations: typed (no restoration), dict (dictionary only), lm (character model only), full (dictionary, then model).
Accuracy is over the question words whose correct spelling has a Kazakh letter (the words that need restoring) and over
all words (a restorer must not break words that were right). Words are not independent: the CI is over questions
(Wilson on fully restored questions).
Usage: python benchmarks/m9_kk_restore.py --seed 42 --split dev
"""

from __future__ import annotations

import argparse
import re
import time
from collections.abc import Callable
from typing import Any

from m7_rag_eval import _belebele, split_of

from uki.lab.data import kaz_rag
from uki.lab.runio import write_run
from uki.lab.stats_basic import wilson
from uki.lab.tokenization import informal_translit, ru_keyboard_kk
from uki.lang.kk_restore import KK_LETTERS, KkRestorer
from uki.lang.translit import informal_latn_to_cyrl
from uki.rag.index import kk_fold

_W = re.compile(r"[а-яёәғқңөұүһі]+")
TYPINGS: dict[str, Callable[[str], str]] = {
    "kk_keyboard": kk_fold,
    "kk_keyboard_ru": ru_keyboard_kk,
    "kk_translit": lambda q: informal_latn_to_cyrl(informal_translit(q)),
}


class _Arm:
    """A restorer, or one of its two parts alone; translit typing uses translit mode, as `dense_query` does."""

    def __init__(self, r: KkRestorer | None, translit: bool) -> None:
        self.r, self.translit = r, translit

    def restore(self, t: str) -> str:
        return t if self.r is None else self.r.restore(t, translit=self.translit)


def _arms(r: KkRestorer, translit: bool) -> dict[str, _Arm]:
    return {"typed": _Arm(None, translit), "dict": _Arm(KkRestorer(r.words, r.words_translit, {}, r.order), translit),
            "lm": _Arm(KkRestorer({}, {}, r.ngrams, r.order), translit), "full": _Arm(r, translit)}  # fmt: skip


def evaluate(arm: Any, questions: list[str], typing: Callable[[str], str]) -> dict[str, Any]:
    need = need_ok = words = words_ok = exact = aligned = 0
    t0 = time.perf_counter()
    for q in questions:
        gold = _W.findall(q.lower())
        got = _W.findall(arm.restore(typing(q)).lower())
        if len(got) != len(gold):  # translit can split or join words; such questions are skipped and counted
            continue
        aligned += 1
        ok = [a == b for a, b in zip(got, gold, strict=True)]
        words, words_ok = words + len(ok), words_ok + sum(ok)
        hard = [o for o, g in zip(ok, gold, strict=True) if any(c in KK_LETTERS for c in g)]
        need, need_ok = need + len(hard), need_ok + sum(hard)
        exact += all(ok)
    ms = (time.perf_counter() - t0) * 1000 / max(len(questions), 1)
    lo, hi = wilson(exact, aligned)
    return {"questions": len(questions), "aligned": aligned, "needs_restoring": need,
            "acc_needs_restoring": round(need_ok / max(need, 1), 4), "acc_all_words": round(words_ok / max(words, 1), 4),
            "exact_questions": round(exact / max(aligned, 1), 4), "exact_ci95": [round(lo, 4), round(hi, 4)],
            "ms_per_question": round(ms, 3)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="unused: deterministic; kept for `uki bench`")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--order", type=int, default=5)
    args = ap.parse_args()
    recs, queries = _belebele()
    kk_passages = [r.text for r in recs if any(c in KK_LETTERS for c in r.text)]
    bele_q = [q for t, q, g in queries if t == "kk" and split_of(g) == args.split]
    corpus, kr_queries, qrels = kaz_rag()
    kr_q = [q["text"] for q in kr_queries if q["_id"] in qrels and split_of(q["_id"]) == args.split]
    t0 = time.perf_counter()
    bele_r = KkRestorer.from_texts(kk_passages, order=args.order)
    train_bele_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    kr_r = KkRestorer.from_texts((c.get("title", "") + " " + c["text"] for c in corpus), order=args.order)
    train_kr_s = time.perf_counter() - t0
    settings = {"belebele": (bele_r, bele_q), "kazrag_cross": (bele_r, kr_q), "kazrag": (kr_r, kr_q)}
    results: dict[str, Any] = {}
    for sname, (rest, qs) in settings.items():
        results[sname] = {t: {a: evaluate(arm, qs, fn) for a, arm in _arms(rest, t == "kk_translit").items()}
                          for t, fn in TYPINGS.items()}  # fmt: skip
    meta = {"belebele_passages": len(kk_passages), "belebele_questions": len(bele_q), "kazrag_passages": len(corpus),
            "kazrag_questions": len(kr_q), "train_s": {"belebele": round(train_bele_s, 2), "kazrag": round(train_kr_s, 2)},
            "model_entries": {"belebele": len(bele_r.ngrams) + len(bele_r.words) + len(bele_r.words_translit),
                              "kazrag": len(kr_r.ngrams) + len(kr_r.words) + len(kr_r.words_translit)}}  # fmt: skip
    md = [f"[LAB] Kazakh letter restoration (ADR-0034), order {args.order}, Belebele split `{args.split}`. "
          "Cells: accuracy on words that need restoring / on all words; fully restored questions [95% CI].", ""]  # fmt: skip
    for sname, by_t in results.items():
        md += [f"### {sname}", "", "| typing | typed | dict | lm | full |", "|---|---|---|---|---|"]
        for t, by_a in by_t.items():
            md.append(f"| {t} | " + " | ".join(
                f"{v['acc_needs_restoring']:.3f} / {v['acc_all_words']:.3f}; {v['exact_questions']:.3f} "
                f"[{v['exact_ci95'][0]:.3f}; {v['exact_ci95'][1]:.3f}]" for v in by_a.values()) + " |")  # fmt: skip
        md.append("")
    md.append(f"Training: {meta['train_s']} s; model entries {meta['model_entries']}; lab CPU.")
    cfg = {"suite": "m9_kk_restore", "seed": args.seed, "split": args.split, "order": args.order}
    print(write_run(cfg, {"meta": meta, "results": results}, "\n".join(md)))  # noqa: T201


if __name__ == "__main__":
    main()
