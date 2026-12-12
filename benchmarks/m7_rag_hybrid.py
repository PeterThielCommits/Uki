"""M7b · [LAB] hybrid RAG (BM25 + a multilingual e5 embedder, RRF) vs BM25 alone on the M7 Belebele corpus.

Same corpus, queries and scoring as M7 (`m7_rag_eval.py`): 976 RU+KZ passages, 900 questions per language plus the
keyboard / Latin / translit variants, the same 60-token chunks. Arms: bm25 (production M7 + the Kazakh query path of
ADR-0031), and for every embedder asked for (`--embedders`, default both e5-small and e5-base, ADR-0032):
dense:<name> (embedder only) and hybrid:<name> (RRF of both, depth 50). With two embedders the run also reports the
paired bootstrap of the per-query R@5 difference hybrid:e5-base − hybrid:e5-small for every query type
(10 000 resamples, the run seed) — the criterion of `docs/ml/REPORTS/M8/PREREG.md` (H4, H5).
With `--restore` every embedder also gets dense+r:<name> and hybrid+r:<name>: the dense query of Kazakh typed without
Kazakh letters is restored first by a `KkRestorer` trained on the indexed Kazakh chunks (ADR-0034), and the run
reports the paired bootstrap hybrid+r − hybrid per query type (`docs/ml/REPORTS/M9/PREREG.md`). `--split dev|test` keeps
the queries of one half (by gold passage, `split_of`); the index always holds every passage.
CPU of the lab container, NOT a phone: latency here says nothing about devices. Query vectors are cached between the
dense and the hybrid arm of one embedder, so the hybrid p50 excludes query embedding; the dense p50 includes it.
Usage: python benchmarks/m7_rag_hybrid.py --seed 42 [--embedders e5-base] [--restore] [--split dev]
"""

from __future__ import annotations

import argparse
import os
import statistics
import tempfile
import time
from typing import Any

import numpy as np
from m7_rag_eval import _belebele, split_of  # same corpus and queries as M7

from uki.core.seeds import seed_everything
from uki.lab.candidates import EMBEDDERS
from uki.lab.embedders import CachedQueries, HFEmbedder
from uki.lab.runio import write_run
from uki.lab.stats_basic import paired_bootstrap, wilson
from uki.lang.kk_restore import KK_LETTERS, KkRestorer
from uki.rag.hybrid import DenseIndex, Embedder, HybridRetriever, dense_query
from uki.rag.index import Hit, QueryConfig, RagIndex

NONINFERIORITY = -0.02  # PREREG H4: lower 95% bound of the hybrid R@5 difference on every query type


class DenseOnly:
    def __init__(self, lex: RagIndex, dense: DenseIndex, emb: Embedder, restorer: KkRestorer | None = None) -> None:
        self.lex, self.dense, self.emb, self.restorer = lex, dense, emb, restorer

    def search(self, query: str, k: int = 5, cfg: QueryConfig = QueryConfig()) -> tuple[Hit, ...]:  # noqa: B008, ARG002
        return self.lex.get(self.dense.search(self.emb.embed([dense_query(query, self.restorer)], "query")[0], k))


def score(arm: Any, queries: list[tuple[str, str, str]]) -> dict[str, Any]:
    """M7 scoring (k = 5, a hit is any chunk of the gold record) plus the per-query hit vector for pairing."""
    hits_by_type: dict[str, list[float]] = {}
    rr_by_type: dict[str, list[float]] = {}
    lat = []
    for qtype, q, gold in queries:
        t0 = time.perf_counter()
        hits = arm.search(q, k=5)
        lat.append(time.perf_counter() - t0)
        ranks = [i for i, h in enumerate(hits) if h.record_id == gold]
        hits_by_type.setdefault(qtype, []).append(float(bool(ranks)))
        rr_by_type.setdefault(qtype, []).append(1 / (ranks[0] + 1) if ranks else 0.0)
    table: dict[str, Any] = {}
    for qtype, h in hits_by_type.items():
        n, k5 = len(h), int(sum(h))
        table[qtype] = {"n": n, "recall@5": round(k5 / n, 4), "recall@5_ci95": [round(x, 4) for x in wilson(k5, n)],
                        "mrr": round(statistics.fmean(rr_by_type[qtype]), 4), "per_query_hit@5": h}  # fmt: skip
    ms = sorted(x * 1000 for x in lat)
    return {
        "by_type": table,
        "latency": {"p50_ms": round(ms[len(ms) // 2], 3), "p95_ms": round(ms[int(0.95 * len(ms))], 3)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=60, help="chunk size, the same default as M7")
    ap.add_argument("--embedders", default="e5-small,e5-base")
    ap.add_argument("--restore", action="store_true", help="add the restored arms (ADR-0034)")
    ap.add_argument("--split", choices=("all", "dev", "test"), default="all")
    args = ap.parse_args()
    names = args.embedders.split(",")
    if not names or any(n not in EMBEDDERS for n in names):
        ap.error(f"--embedders must be a comma list of {sorted(EMBEDDERS)}")
    seed_everything(args.seed)
    recs, queries = _belebele()
    if args.split != "all":
        queries = [q for q in queries if split_of(q[2]) == args.split]
    results: dict[str, Any] = {}
    meta: dict[str, Any] = {"n_docs": len(recs), "n_queries": len(queries), "embedders": {}}
    with tempfile.TemporaryDirectory() as tmp:
        lex = RagIndex(os.path.join(tmp, "rag.sqlite"))
        for r in recs:
            lex.add_record(r, max_tokens=args.max_tokens)
        chunks = [c for r in recs for c in lex.chunks_of(r.id)]
        meta["n_chunks"] = len(chunks)
        results["bm25"] = score(lex, queries)
        restorer = None
        if args.restore:
            t0 = time.perf_counter()
            restorer = KkRestorer.from_texts(c.text for c in chunks if any(ch in KK_LETTERS for ch in c.text.lower()))
            meta["restorer_train_s"] = round(time.perf_counter() - t0, 2)
        for name in names:
            model_id, rev = EMBEDDERS[name]
            emb = CachedQueries(HFEmbedder(model_id, rev))
            t0 = time.perf_counter()
            vecs = emb.embed([c.text for c in chunks], "passage")
            embed_s = time.perf_counter() - t0
            dense = DenseIndex(emb.dim).add([c.chunk_id for c in chunks], [c.record_id for c in chunks], vecs)
            meta["embedders"][name] = {"model": model_id, "revision": rev, "dim": emb.dim,
                                       "passage_embed_s": round(embed_s, 1),
                                       "vectors_bytes": int(np.asarray(dense.vectors).nbytes)}  # fmt: skip
            results[f"dense:{name}"] = score(DenseOnly(lex, dense, emb), queries)
            results[f"hybrid:{name}"] = score(HybridRetriever(lex, dense, emb, depth=args.depth), queries)
            if restorer is not None:
                results[f"dense+r:{name}"] = score(DenseOnly(lex, dense, emb, restorer), queries)
                hy_r = HybridRetriever(lex, dense, emb, depth=args.depth, restorer=restorer)
                results[f"hybrid+r:{name}"] = score(hy_r, queries)
        lex.close()
    types = sorted(results["bm25"]["by_type"])
    paired: dict[str, Any] = {}
    verdict: dict[str, Any] = {}
    if {"e5-small", "e5-base"} <= set(names):
        new, old = results["hybrid:e5-base"]["by_type"], results["hybrid:e5-small"]["by_type"]
        paired = {t: paired_bootstrap(new[t]["per_query_hit@5"], old[t]["per_query_hit@5"], args.seed) for t in types}
        worst = min(paired[t]["ci95"][0] for t in types)  # type: ignore[index]
        verdict = {"H4_noninferior_all_types": worst >= NONINFERIORITY, "worst_lower_bound": worst,
                   "H5_kk_better": paired["kk"]["ci95"][0] > 0}  # type: ignore[index]  # fmt: skip
    restored: dict[str, Any] = {}
    for name in names if args.restore else []:
        new, old = results[f"hybrid+r:{name}"]["by_type"], results[f"hybrid:{name}"]["by_type"]
        restored[name] = {t: paired_bootstrap(new[t]["per_query_hit@5"], old[t]["per_query_hit@5"], args.seed)
                          for t in types}  # fmt: skip
    rows = [f"| {arm} | " + " | ".join(f"{r['by_type'][t]['recall@5']:.3f}" for t in types)
            + f" | {r['latency']['p50_ms']} |" for arm, r in results.items()]  # fmt: skip
    emb_list = ", ".join(f"{k}@{v['revision'][:7]}" for k, v in meta["embedders"].items())
    md = [
        f"[LAB] hybrid RAG on the M7 Belebele corpus: {meta['n_docs']} passages, {meta['n_chunks']} chunks, "
        f"{meta['n_queries']} queries; embedders {emb_list};"
        f" RRF depth {args.depth}. Cells: R@5.", "",
        "| arm | " + " | ".join(types) + " | p50 ms (CPU) |", "|---|" + "---|" * (len(types) + 1), *rows,
    ]  # fmt: skip
    if paired:
        md += ["", "Paired bootstrap, R@5 hybrid:e5-base − hybrid:e5-small [95%]:", "",
               *[f"- {t}: {paired[t]['diff']:+.4f} [{paired[t]['ci95'][0]:+.4f}; {paired[t]['ci95'][1]:+.4f}]" for t in types],
               "", f"PREREG H4 (lower bound ≥ {NONINFERIORITY} on every type): **{verdict['H4_noninferior_all_types']}** "
               f"(worst {verdict['worst_lower_bound']:+.4f}); H5 (kk better): **{verdict['H5_kk_better']}**"]  # fmt: skip
    for name, by_t in restored.items():
        md += ["", f"Paired bootstrap, R@5 hybrid+r:{name} − hybrid:{name} [95%]:", "",
               *[f"- {t}: {by_t[t]['diff']:+.4f} [{by_t[t]['ci95'][0]:+.4f}; {by_t[t]['ci95'][1]:+.4f}]" for t in types]]  # fmt: skip
    for k, v in meta["embedders"].items():
        md.append(
            f"\n{k}: passage embedding {v['passage_embed_s']} s on lab CPU; vectors {v['vectors_bytes'] / 1e6:.1f} MB float32."
        )
    cfg = {"suite": "m7_rag_hybrid", "seed": args.seed, "depth": args.depth, "max_tokens": args.max_tokens,
           "embedders": {n: list(EMBEDDERS[n]) for n in names}, "restore": args.restore, "split": args.split}  # fmt: skip
    print(write_run(cfg, {"meta": meta, "results": results, "paired_hybrid_base_minus_small": paired,
                          "verdict": verdict, "paired_restored_minus_plain": restored}, "\n".join(md)))  # fmt: skip


if __name__ == "__main__":
    main()
