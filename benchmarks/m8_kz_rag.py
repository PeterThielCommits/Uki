"""M8 · [LAB] Kazakh retrieval on native questions: Kaz-RAG-Search-Benchmark (held-out check for Belebele-tuned search).

Belebele (M7) is translated from English and its questions are written against one passage; Kaz-RAG has 300
questions written in Kazakh against 8 370 Kazakh Wikipedia passages, in three categories: natural, inflected
(the answer word appears in another case form) and vocabulary-gap (paraphrase, few shared words). Each passage is
indexed as "title\\ntext" through the production `RagIndex` (300-token chunks, the `add_record` default); a hit is a
chunk of the gold passage. Arms: bm25 (production), bm25_m7 (the M7 query: `kk_morph=False`), dense (embedder only), hybrid and
hybrid_m7 (RRF, depth 50). Paired bootstrap of per-query nDCG@10 differences (10 000 resamples, the run seed).
Metrics per category: recall@5 with a Wilson 95% interval, recall@1, MRR@10 and nDCG@10 (one relevant passage, so
nDCG@10 = 1 / log2(rank + 1)). Search changes are tuned on Belebele only; this set is not used to tune (ADR-0031).
CPU of the lab container, NOT a phone.
`--typing kk_keyboard_ru|kk_translit` types every question as a user without Kazakh letters would (і → ы, as the real
class chat does; or keyboard translit, ADR-0033), and the arms dense+r / hybrid+r restore the dense query with a
`KkRestorer` trained on the indexed Kazakh chunks (ADR-0034, `docs/ml/REPORTS/M9/PREREG.md`).
Usage: python benchmarks/m8_kz_rag.py --seed 42 [--arms bm25_m7,bm25] [--embedder e5-small|e5-base] [--typing kk_keyboard_ru]
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import tempfile
import time
from typing import Any

import numpy as np
from m7_rag_eval import split_of

from uki.core.seeds import seed_everything
from uki.ingest.base import ImportContext, make_record
from uki.lab.candidates import DEFAULT_EMBEDDER, EMBEDDERS
from uki.lab.data import KAZRAG, kaz_rag
from uki.lab.runio import write_run
from uki.lab.stats_basic import paired_bootstrap, wilson
from uki.lab.tokenization import informal_translit, ru_keyboard_kk
from uki.rag.index import Hit, QueryConfig, RagIndex


def _records(corpus: list[dict[str, Any]]) -> tuple[list[Any], dict[str, str]]:
    recs, rid_to_cid = [], {}
    for p in corpus:
        rec = make_record(source_type="txt", ctx=ImportContext("owner", f"kazrag:{p['_id']}"), loc={},
                          text=f"{p['title']}\n{p['text']}", ts="2026-01-01T00:00:00Z", role="user")  # fmt: skip
        recs.append(rec)
        rid_to_cid[rec.id] = p["_id"]
    return recs, rid_to_cid


class WithConfig:
    """An arm searched with a fixed `QueryConfig` (the M7 query, `kk_morph=False`, next to production)."""

    def __init__(self, arm: Any, cfg: QueryConfig) -> None:
        self.arm, self.cfg = arm, cfg

    def search(self, query: str, k: int = 5) -> tuple[Hit, ...]:
        return tuple(self.arm.search(query, k=k, cfg=self.cfg))


def _ndcg(rank: int | None) -> float:
    return 1 / math.log2(rank + 2) if rank is not None else 0.0


def _score(
    arm: Any, queries: list[dict[str, Any]], qrels: dict[str, str], rid_to_cid: dict[str, str]
) -> dict[str, Any]:
    per: dict[str, list[tuple[int | None]]] = {}
    lat, ndcg = [], []
    for q in queries:
        t0 = time.perf_counter()
        hits: tuple[Hit, ...] = arm.search(q["text"], k=10)
        lat.append(time.perf_counter() - t0)
        cids = list(dict.fromkeys(rid_to_cid[h.record_id] for h in hits))  # passages, not chunks
        rank = cids.index(qrels[q["_id"]]) if qrels[q["_id"]] in cids else None
        ndcg.append(_ndcg(rank))
        for cat in (q["metadata"]["category"], "all"):
            per.setdefault(cat, []).append((rank,))
    out: dict[str, Any] = {}
    for cat, ranks in per.items():
        r = [x[0] for x in ranks]
        n, k5 = len(r), sum(x is not None and x < 5 for x in r)
        out[cat] = {"n": n, "recall@1": round(sum(x == 0 for x in r) / n, 4), "recall@5": round(k5 / n, 4),
                    "recall@5_ci95": [round(v, 4) for v in wilson(k5, n)],
                    "mrr@10": round(statistics.fmean(1 / (x + 1) if x is not None else 0.0 for x in r), 4),
                    "ndcg@10": round(statistics.fmean(_ndcg(x) for x in r), 4)}  # fmt: skip
    ms = sorted(x * 1000 for x in lat)
    out["per_query_ndcg@10"] = [round(x, 6) for x in ndcg]
    out["latency"] = {"p50_ms": round(ms[len(ms) // 2], 3), "p95_ms": round(ms[int(0.95 * len(ms))], 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default="bm25_m7,bm25,dense,hybrid_m7,hybrid")
    ap.add_argument("--embedder", default=DEFAULT_EMBEDDER, choices=sorted(EMBEDDERS))
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--typing", choices=("kk", "kk_keyboard_ru", "kk_translit"), default="kk")
    ap.add_argument("--split", choices=("all", "dev", "test"), default="all", help="question half by id (`split_of`)")
    args = ap.parse_args()
    seed_everything(args.seed)
    arms_wanted = args.arms.split(",")
    corpus, queries, qrels = kaz_rag()
    typed = {"kk": lambda q: q, "kk_keyboard_ru": ru_keyboard_kk, "kk_translit": informal_translit}[args.typing]
    queries = [q | {"text": typed(q["text"])} for q in queries if args.split in ("all", split_of(q["_id"]))]
    recs, rid_to_cid = _records(corpus)
    meta: dict[str, Any] = {"n_passages": len(corpus), "n_queries": len(queries)}
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        lex = RagIndex(os.path.join(tmp, "rag.sqlite"))
        t0 = time.perf_counter()
        for r in recs:
            lex.add_record(r, max_tokens=args.max_tokens)
        meta |= {"n_chunks": lex.count(), "bm25_build_s": round(time.perf_counter() - t0, 2)}
        arms: dict[str, Any] = {"bm25": lex, "bm25_m7": WithConfig(lex, QueryConfig(kk_morph=False))}
        if {"dense", "hybrid", "dense+r", "hybrid+r"} & set(arms_wanted):
            from m7_rag_hybrid import DenseOnly  # noqa: PLC0415 - torch only when a dense arm is asked for

            from uki.lab.embedders import CachedQueries, HFEmbedder  # noqa: PLC0415
            from uki.lang.kk_restore import KK_LETTERS, KkRestorer  # noqa: PLC0415
            from uki.rag.hybrid import DenseIndex, HybridRetriever  # noqa: PLC0415

            model_id, rev = EMBEDDERS[args.embedder]
            emb = CachedQueries(HFEmbedder(model_id, rev))
            chunks = [c for r in recs for c in lex.chunks_of(r.id)]
            t0 = time.perf_counter()
            vecs = emb.embed([c.text for c in chunks], "passage")
            meta |= {"embedder": model_id, "embedder_revision": rev, "dim": emb.dim,
                     "passage_embed_s": round(time.perf_counter() - t0, 1)}  # fmt: skip
            dense = DenseIndex(emb.dim).add([c.chunk_id for c in chunks], [c.record_id for c in chunks], vecs)
            meta["vectors_bytes"] = int(np.asarray(dense.vectors).nbytes)
            hybrid = HybridRetriever(lex, dense, emb, depth=args.depth)
            arms |= {"dense": DenseOnly(lex, dense, emb), "hybrid": hybrid,
                     "hybrid_m7": WithConfig(hybrid, QueryConfig(kk_morph=False))}  # fmt: skip
            if {"dense+r", "hybrid+r"} & set(arms_wanted):
                t0 = time.perf_counter()
                restorer = KkRestorer.from_texts(c.text for c in chunks if any(x in KK_LETTERS for x in c.text.lower()))
                meta["restorer_train_s"] = round(time.perf_counter() - t0, 2)
                arms |= {"dense+r": DenseOnly(lex, dense, emb, restorer),
                         "hybrid+r": HybridRetriever(lex, dense, emb, depth=args.depth, restorer=restorer)}  # fmt: skip
        for name in arms_wanted:
            results[name] = _score(arms[name], queries, qrels, rid_to_cid)
        lex.close()
    pairs = {}
    for new, old in (("bm25", "bm25_m7"), ("hybrid", "hybrid_m7"), ("hybrid", "bm25"), ("dense", "bm25"),
                     ("hybrid+r", "hybrid"), ("dense+r", "dense"), ("hybrid+r", "bm25")):  # fmt: skip
        if new in results and old in results:
            pairs[f"{new} - {old}"] = paired_bootstrap(
                results[new]["per_query_ndcg@10"], results[old]["per_query_ndcg@10"], args.seed
            )
    cats = ("natural", "inflected", "vocabulary-gap", "all")
    rows = []
    for name, res in results.items():
        cells = [f"{res[c]['ndcg@10']:.3f} / {res[c]['recall@5']:.3f}" for c in cats]
        rows.append(f"| {name} | " + " | ".join(cells) + f" | {res['latency']['p50_ms']} |")
    md = "\n".join([
        f"[LAB] Kaz-RAG ({KAZRAG[0]}@{KAZRAG[1][:7]}): {meta['n_passages']} passages, {meta['n_chunks']} chunks, "
        f"{meta['n_queries']} native Kazakh questions, typed `{args.typing}`. Cells: nDCG@10 / recall@5.", "",
        "| arm | " + " | ".join(cats) + " | p50 ms (CPU) |", "|---|" + "---|" * (len(cats) + 1), *rows, "",
        "Paired bootstrap, nDCG@10 difference over all queries [95%]:", "",
        *[f"- {k}: {v['diff']:+.4f} [{v['ci95'][0]:+.4f}; {v['ci95'][1]:+.4f}]" for k, v in pairs.items()],
    ])  # fmt: skip
    cfg = {"suite": "m8_kz_rag", "seed": args.seed, "arms": arms_wanted, "max_tokens": args.max_tokens,
           "depth": args.depth, "embedder": list(EMBEDDERS[args.embedder]), "dataset": list(KAZRAG),
           "typing": args.typing, "split": args.split}  # fmt: skip
    print(write_run(cfg, {"meta": meta, "results": results, "paired": pairs}, md))


if __name__ == "__main__":
    main()
