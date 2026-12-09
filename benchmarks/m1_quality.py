"""M1 · Belebele RU/KZ log-likelihood MC on CPU. One run dir per model (partial results survive).

Usage: python benchmarks/m1_quality.py --seed 42 --n 100 --models Qwen/Qwen3-0.6B ...
Several --models run one fresh process each: peak RSS (ru_maxrss) is a process-lifetime high-water mark, so a shared
process would report the largest earlier model's peak for every later model (review 3).
"""

from __future__ import annotations

import argparse
import random
import resource
import shutil
import subprocess  # noqa: S404 - re-runs this script, fixed argv
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from uki.core.seeds import seed_everything
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.runio import write_run
from uki.lab.stats_basic import wilson

LANGS = ("rus_Cyrl", "kaz_Cyrl")


def load(model_id: str, revision: str):
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, revision=revision, cache_dir=CACHE, dtype=torch.bfloat16)
    except (ValueError, KeyError):
        return AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, cache_dir=CACHE, dtype=torch.bfloat16
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--keep-weights", action="store_true")
    args = ap.parse_args(argv)
    if len(args.models) > 1:  # one process per model: per-model peak RSS
        keep = ["--keep-weights"] if args.keep_weights else []
        for model_id in args.models:
            cmd = [sys.executable, __file__, "--seed", str(args.seed), "--n", str(args.n), *keep, "--models", model_id]
            subprocess.run(cmd, check=True)  # noqa: S603
        return
    torch.set_num_threads(4)
    by_id = {c.model_id: c for c in CANDIDATES}
    for model_id in args.models:
        cand = by_id[model_id]
        seed_everything(args.seed)
        idx = sorted(random.Random(args.seed).sample(range(900), args.n))
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(model_id, revision=cand.revision, cache_dir=CACHE)
        model = load(model_id, cand.revision).eval()
        n_params = sum(p.numel() for p in model.parameters())
        load_s = time.time() - t0
        metrics: dict = {"model": model_id, "revision": cand.revision, "params": n_params, "load_s": round(load_s, 1),
                         "q4_weight_gb_est": round(n_params * 0.5625 / 1e9, 3), "bf16_weight_gb": round(n_params * 2 / 1e9, 3)}  # fmt: skip
        for lang in LANGS:
            rows = belebele(lang)
            t1 = time.time()
            res = score_items(model, tok, belebele_items([rows[i] for i in idx]))
            lo, hi = wilson(res["hits_norm"], res["n"])
            metrics[lang] = {
                **res,
                "acc_norm_ci95": [round(lo, 4), round(hi, 4)],
                "seconds": round(time.time() - t1, 1),
            }
        metrics["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
        cfg = {"suite": "base-select/belebele-ll", "seed": args.seed, "n_per_lang": args.n, "model": model_id,
               "revision": cand.revision, "template": "Passage/Question/Answer (en), option scored as continuation",
               "dtype": "bf16", "device": "cpu-4vcpu", "belebele_indices_sha": hash(tuple(idx)) & 0xFFFFFFFF}  # fmt: skip
        md = "| lang | acc | acc_norm | 95% CI (acc_norm) |\n|---|---|---|---|\n" + "\n".join(
            f"| {lang} | {metrics[lang]['acc']:.3f} | {metrics[lang]['acc_norm']:.3f} | {metrics[lang]['acc_norm_ci95']} |"
            for lang in LANGS
        )
        out = write_run(cfg, metrics, f"Model {model_id}@{cand.revision[:7]}\n\n{md}\n")
        print(out, model_id, {lang: metrics[lang]["acc_norm"] for lang in LANGS}, flush=True)
        del model
        if not args.keep_weights:
            shutil.rmtree(CACHE / f"models--{model_id.replace('/', '--')}", ignore_errors=True)


if __name__ == "__main__":
    main()
