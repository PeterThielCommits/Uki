"""K3 · native Kazakh multiple choice (ADR-0038): ENT, Constitution, Dastur, KazMMLU-kk, for any candidate (CPU).

Scored by option log-likelihood with a Kazakh frame; primary metric acc_norm (log-prob per UTF-8 byte), as in M1.
Each model's result is cached in `.cache/kk/k3/<tag>.json`, so a dropped session resumes at the next model. Same items
for every model (fixed seed), so models are compared item by item (paired bootstrap), not by two noisy means.

Usage: PYTHONHASHSEED=42 python benchmarks/k3_kk_native_eval.py --seed 42 --n 200 \
         --models Qwen/Qwen3-0.6B Qwen/Qwen3-0.6B+.cache/kk/run_full/adapter Qwen/Qwen3-1.7B
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

from uki.lab.data import CACHE
from uki.lab.kk_corpus import ShingleIndex
from uki.lab.kk_eval import (
    KkItem,
    chance,
    dedup,
    ent_items,
    kazmmlu_items,
    passage_items,
    stratified,
    texts_for_barrier,
    unique,
    wilson,
)
from uki.lab.runio import write_run

ENT = ("kz-transformers/kazakh-unified-national-testing-mc", "017d1f7d1c3d88159660cdd8964c8f9751a0ce3d")  # Apache-2.0
CONST = ("kz-transformers/kazakh-constitution-mc", "dd87a1e1f6c88d749409e7ea9f71909e243738e6")  # Apache-2.0
DASTUR = ("kz-transformers/kazakh-dastur-mc", "edd3458ba6ea88bd93be7e1b0a72beb3d3348188")  # Apache-2.0
KAZMMLU = ("MBZUAI/KazMMLU", "567b9e3fea223afc7d7ea98f7255c4c5b140f91a")  # CC-BY-NC-4.0: internal eval only
ENT_SKIP = {"english"}  # an English exam, not Kazakh
OUT = Path(".cache/kk/k3")
SETS = ("ent", "constitution", "dastur", "kazmmlu")


def _get(repo: tuple[str, str], name: str) -> str:
    return hf_hub_download(repo[0], name, repo_type="dataset", revision=repo[1], cache_dir=CACHE)


def load_all() -> tuple[dict[str, list[KkItem]], dict[str, int]]:
    ent: list[KkItem] = []
    for f in sorted(list_repo_files(ENT[0], repo_type="dataset", revision=ENT[1])):
        if f.startswith("data/") and f.endswith(".parquet") and f[5:].split("-")[0] not in ENT_SKIP:
            ent += ent_items(pd.read_parquet(_get(ENT, f)).to_dict("records"), subject=f[5:].split("-")[0])
    const = passage_items("constitution", pd.read_parquet(_get(CONST, "data/test-00000-of-00001.parquet")).to_dict("records"))
    dastur = passage_items("dastur", pd.read_parquet(_get(DASTUR, "data/test-00000-of-00001.parquet")).to_dict("records"))
    kmm: list[KkItem] = []
    for f in sorted(list_repo_files(KAZMMLU[0], repo_type="dataset", revision=KAZMMLU[1])):
        if f.endswith("/test.csv") and "in kaz)" in f:
            kmm += kazmmlu_items(pd.read_csv(_get(KAZMMLU, f)).to_dict("records"))
    ent_u = unique(ent)
    kmm_u, overlap = dedup(ent_u, kmm)
    stats = {"ent_raw": len(ent), "ent_unique": len(ent_u), "constitution": len(const), "dastur": len(dastur),
             "kazmmlu_kk_raw": len(kmm), "kazmmlu_dropped_as_ent_or_repeat": overlap}  # fmt: skip
    sets = {"ent": ent_u, "constitution": unique(const), "dastur": unique(dastur), "kazmmlu": kmm_u}
    return sets, stats


def train_index(corpus_files: list[Path]) -> ShingleIndex:
    big = ShingleIndex()
    for p in corpus_files:
        if p.exists():
            for x in p.read_text(encoding="utf-8").splitlines():
                if x:
                    big.add(json.loads(x)["text"])
    return big


def drop_contaminated(items: list[KkItem], big: ShingleIndex) -> tuple[list[KkItem], int]:
    """Items sharing a word 6-gram (question, context or options) with a training file are not scored: a tuned model
    could have read them. Done before drawing, so every model and every n sees only clean items."""
    keep = [it for it, t in zip(items, texts_for_barrier(items), strict=True) if big.hits(t) == 0]
    return keep, len(items) - len(keep)


def score_model(spec: str, draws: dict[str, list[KkItem]]) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    from uki.lab.candidates import CANDIDATES
    from uki.lab.lora_lab import load_base
    from uki.lab.mc_eval import score_items

    model_id, _, adapter = spec.partition("+")
    cand = next(c for c in CANDIDATES if c.model_id == model_id)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model_id, revision=cand.revision, cache_dir=CACHE)
    model = load_base(model_id, cand.revision, torch.bfloat16)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    res: dict[str, Any] = {"spec": spec, "revision": cand.revision}
    for name, items in draws.items():
        t = time.time()
        r = score_items(model, tok, items)  # type: ignore[arg-type]  # KkItem has prefix/options/correct
        r["seconds"] = round(time.time() - t, 1)
        res[name] = r
        print(f"{spec} {name}: acc_norm {r['acc_norm']:.3f} n={r['n']} {r['seconds']}s", flush=True)  # noqa: T201
    return res


def _tag(spec: str) -> str:
    return spec.replace("/", "_").replace("+", "__").replace(".", "-")


def _paired(a: list[int], b: list[int], seed: int, n: int = 4000) -> tuple[float, float, float]:
    d = [y - x for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)  # noqa: S311
    means = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return statistics.fmean(d), means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=200, help="items per set (fewer if the set is smaller)")
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B"], help="model_id or model_id+adapter_dir")
    ap.add_argument("--baseline", default=None, help="spec the others are compared with (default: the first)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sets, load_stats = load_all()
    big = train_index([Path(f".cache/kk/{n}.jsonl") for n in ("train_kk", "train_abai", "train_ru")])
    contamination = {}
    for k in list(sets):
        sets[k], contamination[k] = drop_contaminated(sets[k], big)
    draws = {k: stratified(v, args.n, args.seed) for k, v in sets.items()}
    results = {}
    for spec in args.models:
        cache = OUT / f"{_tag(spec)}-n{args.n}-s{args.seed}.json"
        if cache.exists():
            results[spec] = json.loads(cache.read_text())
            continue
        results[spec] = score_model(spec, draws)
        cache.write_text(json.dumps(results[spec]), encoding="utf-8")
    base = args.baseline or args.models[0]
    m: dict[str, Any] = {"load": load_stats, "dropped_as_in_training_files": contamination, "training_shingles": len(big),
                         "n": {k: len(v) for k, v in draws.items()},
                         "chance": {k: round(chance(v), 4) for k, v in draws.items()}, "models": {}}  # fmt: skip
    lines = ["acc_norm (log-prob per byte of the option), Wilson 95% CI; chance = mean 1/#options of the drawn items.", "",
             "| model | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]  # fmt: skip
    lines.append("| chance | " + " | ".join(f"{m['chance'][s]:.3f}" for s in SETS) + " |")
    for spec, r in results.items():
        row = {}
        for s in SETS:
            hits = sum(int(x[1]) for x in r[s]["per_item"])
            lo, hi = wilson(hits, r[s]["n"])
            row[s] = {"acc": r[s]["acc"], "acc_norm": r[s]["acc_norm"], "lo": lo, "hi": hi,
                      "above_chance": lo > m["chance"][s], "seconds": r[s]["seconds"]}  # fmt: skip
            if spec != base:
                g, glo, ghi = _paired([int(x[1]) for x in results[base][s]["per_item"]], [int(x[1]) for x in r[s]["per_item"]], args.seed)  # fmt: skip
                row[s] |= {"vs_baseline": g, "vs_lo": glo, "vs_hi": ghi}
        m["models"][spec] = row
        cells = []
        for s in SETS:
            c = row[s]
            mark = "**" if c["above_chance"] else ""
            vs = f"; Δ {c['vs_baseline']:+.3f} [{c['vs_lo']:+.3f}, {c['vs_hi']:+.3f}]" if "vs_baseline" in c else ""
            cells.append(f"{mark}{c['acc_norm']:.3f}{mark} [{c['lo']:.3f}, {c['hi']:.3f}]{vs}")
        lines.append(f"| {spec} | " + " | ".join(cells) + " |")
    lines += ["", f"**bold** = lower CI bound above chance. Δ = paired difference vs `{base}` (bootstrap over items).",
              f"Items: {m['n']}; load: {load_stats}; items dropped before drawing as sharing a 6-gram with training files: {contamination}"]  # fmt: skip
    cfg = {"seed": args.seed, "n": args.n, "models": args.models, "baseline": base, "primary": "acc_norm",
           "sources": {"ent": ENT, "constitution": CONST, "dastur": DASTUR, "kazmmlu": KAZMMLU}}  # fmt: skip
    print(write_run(cfg, m, "\n".join(lines) + "\n"))  # noqa: T201


if __name__ == "__main__":
    main()
