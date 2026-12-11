"""M7b · [LAB] hybrid RAG (BM25 + multilingual-e5-small, RRF) vs BM25 alone on the M7 Belebele corpus.

Same corpus, queries and scoring as M7 (`m7_rag_eval.py`): 976 RU+KZ passages, 900 questions per language plus the
keyboard / Latin / translit variants, the same 60-token chunks. Arms: bm25 (production M7), dense (embedder only), hybrid (RRF of both, depth 50).
CPU of the lab container, NOT a phone: latency here says nothing about devices.
Usage: python benchmarks/m7_rag_hybrid.py --seed 42
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from typing import Any

import numpy as np
from m7_rag_eval import _belebele, _score  # same corpus and scoring as M7

from uki.core.seeds import seed_everything
from uki.lab.embedders import E5_SMALL, HFEmbedder
from uki.lab.runio import write_run
from uki.rag.hybrid import DenseIndex, HybridRetriever, dense_query
from uki.rag.index import Hit, QueryConfig, RagIndex


class DenseOnly:
    def __init__(self, lex: RagIndex, dense: DenseIndex, emb: HFEmbedder) -> None:
        self.lex, self.dense, self.emb = lex, dense, emb

    def search(self, query: str, k: int = 5, cfg: QueryConfig = QueryConfig()) -> tuple[Hit, ...]:  # noqa: B008, ARG002
        return self.lex.get(self.dense.search(self.emb.embed([dense_query(query)], "query")[0], k))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=60, help="chunk size, the same default as M7")
    args = ap.parse_args()
    seed_everything(args.seed)
    recs, queries = _belebele()
    emb = HFEmbedder()
    with tempfile.TemporaryDirectory() as tmp:
        lex = RagIndex(os.path.join(tmp, "rag.sqlite"))
        for r in recs:
            lex.add_record(r, max_tokens=args.max_tokens)
        chunks = [c for r in recs for c in lex.chunks_of(r.id)]
        t0 = time.perf_counter()
        vecs = emb.embed([c.text for c in chunks], "passage")
        embed_s = time.perf_counter() - t0
        dense = DenseIndex(emb.dim).add([c.chunk_id for c in chunks], [c.record_id for c in chunks], vecs)
        arms: dict[str, Any] = {"bm25": lex, "dense": DenseOnly(lex, dense, emb),
                                "hybrid": HybridRetriever(lex, dense, emb, depth=args.depth)}  # fmt: skip
        results = {name: _score(arm, queries, QueryConfig()) for name, arm in arms.items()}
        lex.close()
    types = sorted(results["bm25"][0])
    rows = [f"| {name} | " + " | ".join(f"{t[q]['recall@5']:.3f} [{t[q]['recall@5_ci95'][0]:.3f}; {t[q]['recall@5_ci95'][1]:.3f}]"
                                         for q in types) + f" | {lat['p50_ms']} |" for name, (t, lat) in results.items()]  # fmt: skip
    meta = {"n_docs": len(recs), "n_chunks": len(chunks), "n_queries": len(queries), "embedder": E5_SMALL[0],
            "embedder_revision": E5_SMALL[1], "dim": emb.dim, "passage_embed_s": round(embed_s, 2),
            "vectors_bytes": int(np.asarray(dense.vectors).nbytes)}  # fmt: skip
    md = "\n".join([
        f"[LAB] hybrid RAG on the M7 Belebele corpus: {meta['n_docs']} passages, {meta['n_chunks']} chunks, "
        f"{meta['n_queries']} queries; embedder {E5_SMALL[0]}@{E5_SMALL[1][:7]} (dim {emb.dim}); RRF depth {args.depth}.",
        "", "| arm | " + " | ".join(f"{q} R@5 [95% Wilson]" for q in types) + " | p50 ms (CPU) |",
        "|---|" + "---|" * (len(types) + 1), *rows, "",
        f"Passage embedding {embed_s:.1f} s on lab CPU; vectors {meta['vectors_bytes'] / 1e6:.1f} MB float32.",
    ])  # fmt: skip
    cfg = {"suite": "m7_rag_hybrid", "seed": args.seed, "depth": args.depth, "max_tokens": args.max_tokens,
           "embedder": list(E5_SMALL)}  # fmt: skip
    print(write_run(cfg, {"meta": meta, "results": {k: v[0] for k, v in results.items()},
                          "latency": {k: v[1] for k, v in results.items()}}, md))  # fmt: skip


if __name__ == "__main__":
    main()
