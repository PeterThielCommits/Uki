"""M7 · RAG v0 retrieval on synthetic persona notes (see docs/ml/REPORTS/M7/PREREG.md).

Belebele query types kk_translit / ru_translit (added 2026-12-10, before the query-side change they measure): the
same questions typed on a Latin keyboard without Kazakh letters, the way most chats are typed.

Query type kk_keyboard_ru (added 2026-12-12, before the change of ADR-0033): the Kazakh question on a Russian
keyboard as a real class chat types it (і → ы, `ru_keyboard_kk`); kk_keyboard keeps the rarer і → и habit.

Usage: python benchmarks/m7_rag_eval.py --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import re
import statistics
import tempfile
import time

from uki.core.seeds import seed_everything
from uki.ingest.base import ImportContext, make_record
from uki.lab.data import belebele
from uki.lab.runio import write_run
from uki.lab.stats_basic import wilson
from uki.lab.tokenization import informal_translit, ru_informal_translit, ru_keyboard_kk
from uki.lang.translit import cyrl_to_latn
from uki.rag.index import QueryConfig, RagIndex, kk_fold
from uki.synth.personas import make_personas
from uki.synth.world import build_world

_DEF = re.compile(r"^- \*\*(.+?)\*\* — (.+?)\.?$")
_Q = {"ru": "Что такое {t}?", "kk": "{t} дегеніміз не?"}
_SUF = {"ru": ("ами", "ов", "ой"), "kk": ("дың", "ға", "лар")}
ABLATIONS = {
    "full": QueryConfig(),
    "no_stem": QueryConfig(stem=False),
    "no_fold": QueryConfig(fold=False),
    "no_translit": QueryConfig(translit=False),
    "bare": QueryConfig(stem=False, fold=False, translit=False),
}


def _corpus(seed: int):
    notes = {}
    for p in make_personas(24, seed):
        for n in build_world(p, seed, n_messages=10).notes:
            notes.setdefault(n.text, n)
    recs = [make_record(source_type="md", ctx=ImportContext("owner", f"note{i}.md"), loc={}, text=n.text,
                        ts="2026-01-01T00:00:00Z", role="user") for i, n in enumerate(notes.values())]  # fmt: skip
    return recs, [n.lang for n in notes.values()]


def _queries(recs, langs, rng: random.Random):
    out: list[tuple[str, str, str]] = []  # (type, query, gold record id)
    for rec, lang in zip(recs, langs, strict=True):
        for line in rec.text.splitlines():
            m = _DEF.match(line.strip())
            if not m:
                continue
            term, definition = m.group(1), m.group(2)
            q = _Q[lang].format(t=term)
            out.append(("term", q, rec.id))
            words = [w for w in re.findall(r"\w+", definition) if len(w) > 4]
            if len(words) >= 3:
                picked = rng.sample(words, 3)
                out.append(("para", " ".join(w[: -rng.choice((1, 2))] + rng.choice(_SUF[lang]) for w in picked), rec.id))
            if lang == "kk":
                out.append(("kk_keyboard", kk_fold(q), rec.id))
                out.append(("kk_latin", cyrl_to_latn(q), rec.id))
    return out


def split_of(gold: str) -> str:
    """Stable dev/test half of the Belebele queries, by gold passage: both questions of a passage share a half."""
    return "dev" if hashlib.sha256(gold.encode()).digest()[0] % 2 == 0 else "test"


def _belebele():
    recs, queries, seen = [], [], {}
    for code, lang in (("rus_Cyrl", "ru"), ("kaz_Cyrl", "kk")):
        for row in belebele(code):
            text = row["flores_passage"]
            if text not in seen:
                rec = make_record(source_type="txt", ctx=ImportContext("owner", f"{code}:{row['link']}"), loc={},
                                  text=text, ts="2026-01-01T00:00:00Z", role="user")  # fmt: skip
                seen[text] = rec.id
                recs.append(rec)
            q, gold = row["question"], seen[text]
            queries.append((lang, q, gold))
            if lang == "kk":
                queries.append(("kk_keyboard", kk_fold(q), gold))
                queries.append(("kk_latin", cyrl_to_latn(q), gold))
                queries.append(("kk_translit", informal_translit(q), gold))
                queries.append(("kk_keyboard_ru", ru_keyboard_kk(q), gold))
            else:
                queries.append(("ru_translit", ru_informal_translit(q), gold))
    return recs, queries


def _table_md(results) -> str:
    types = sorted(next(iter(results.values()))[0])
    md = "| ablation | " + " | ".join(f"{t} R@5" for t in types) + " | p50 ms |\n|" + "---|" * (len(types) + 2) + "\n"
    for name, (table, latency) in results.items():
        md += f"| {name} | " + " | ".join(f"{table[t]['recall@5']:.3f} (n={table[t]['n']})" for t in types) + f" | {latency['p50_ms']} |\n"
    return md


def _run(recs, queries, max_tokens: int):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rag.sqlite")
        with RagIndex(path) as idx:
            t0 = time.perf_counter()
            reps = [idx.add_record(r, max_tokens=max_tokens) for r in recs]
            rep = type(reps[0])(sum(x.added for x in reps), sum(x.skipped_secret for x in reps), sum(x.duplicates for x in reps))
            build_s = time.perf_counter() - t0
            results = {name: _score(idx, queries, cfg) for name, cfg in ABLATIONS.items()}
        size = os.path.getsize(path)
    meta = {"n_docs": len(recs), "n_chunks": rep.added, "skipped_secret": rep.skipped_secret,
            "build_s": round(build_s, 3), "index_bytes": size}  # fmt: skip
    return meta, results


def _score(idx: RagIndex, queries, cfg: QueryConfig):
    res: dict[str, dict[str, list[float]]] = {}
    lat: list[float] = []
    for qtype, q, gold in queries:
        t0 = time.perf_counter()
        hits = idx.search(q, k=5, cfg=cfg)
        lat.append(time.perf_counter() - t0)
        ranks = [i for i, h in enumerate(hits) if h.record_id == gold]
        r = res.setdefault(qtype, {"r1": [], "r5": [], "rr": []})
        r["r1"].append(float(bool(ranks) and ranks[0] == 0))
        r["r5"].append(float(bool(ranks)))
        r["rr"].append(1 / (ranks[0] + 1) if ranks else 0.0)
    table = {}
    for qtype, r in res.items():
        n, k5 = len(r["r5"]), int(sum(r["r5"]))
        table[qtype] = {"n": n, "recall@1": round(statistics.fmean(r["r1"]), 4), "recall@5": round(k5 / n, 4),
                        "recall@5_ci95": [round(x, 4) for x in wilson(k5, n)], "mrr": round(statistics.fmean(r["rr"]), 4)}  # fmt: skip
    lat_ms = sorted(x * 1000 for x in lat)
    return table, {"p50_ms": round(lat_ms[len(lat_ms) // 2], 3), "p95_ms": round(lat_ms[int(0.95 * len(lat_ms))], 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=60)
    args = ap.parse_args()
    seed_everything(args.seed)
    b_recs, b_queries = _belebele()
    b_meta, b_res = _run(b_recs, b_queries, args.max_tokens)
    s_recs, langs = _corpus(args.seed)
    s_meta, s_res = _run(s_recs, _queries(s_recs, langs, random.Random(args.seed)), args.max_tokens)  # noqa: S311
    pack = lambda res: {k: {"by_type": v[0], "latency": v[1]} for k, v in res.items()}  # noqa: E731
    metrics = {"belebele": {**b_meta, "ablations": pack(b_res)}, "synthetic_mechanics": {**s_meta, "ablations": pack(s_res)}}
    cfg = {"suite": "rag/m7-v0", "seed": args.seed, "max_tokens": args.max_tokens, "overlap": 0.15, "k": 5,
           "device": "cpu-4vcpu", "primary": "belebele rus_Cyrl+kaz_Cyrl"}  # fmt: skip
    md = (f"## Primary: Belebele (docs={b_meta['n_docs']}, chunks={b_meta['n_chunks']}, index={b_meta['index_bytes']} B)\n\n"
          f"{_table_md(b_res)}\n## Secondary (mechanics): synthetic notes (docs={s_meta['n_docs']})\n\n{_table_md(s_res)}")  # fmt: skip
    print(write_run(cfg, metrics, md))


if __name__ == "__main__":
    main()
