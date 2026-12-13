"""W6 · LoRA on real human chat text: does cleaning the data matter? (lab, CPU, oasst2 ru)

Pre-registered (docs/ml/adr/0027-messenger-imports-and-clean-chat-corpus.md) before the first training run:
  arms       clean       threads made of clean messages only (rules: uki.lab.chat_corpus)
             unfiltered  threads through every message, as a naive import would take them
             rejected    unfiltered examples whose TARGET message fails at least one rule
  equal      the same number of training examples and optimizer steps in every arm; same seeds
  pipeline   every arm goes through the product path: threads -> Telegram result.json and WhatsApp exports (both
             importers, 4 phone formats) -> PII scrub -> dedup -> style examples (uki.dataset.build)
  test       clean threads of held-out conversation trees (no tree is in both) -> Δ NLL per target token vs base
  forgetting Belebele FLORES passages ru + kk (never trained on) -> Δ NLL vs base
  primary    Δ test NLL (arm - base), seed-averaged per example, 95% bootstrap CI; clean vs each other arm: paired
             difference with 95% bootstrap CI. Hypothesis H1: clean < unfiltered; H2: clean < rejected.
Usage: python benchmarks/w6_chat_lora.py --seed 42 --steps 60 --seeds 2
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections.abc import Sequence
from typing import Any

import torch
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.types import Example, Msg
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.candidates import CANDIDATES
from uki.lab.chat_corpus import OWNER_ID, OWNER_NAME, as_telegram, as_whatsapp, audit, load_oasst2, threads, tree_bucket
from uki.lab.data import CACHE, belebele
from uki.lab.families import template_for
from uki.lab.lora_lab import LoraRecipe, evaluate_nll, load_base, train_lora
from uki.lab.runio import write_run
from uki.synth.whatsapp import FORMATS
from uki.train.masking import encode_example

ARMS = ("clean", "unfiltered", "rejected")
LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))


def _records(ths: Sequence[Sequence[dict[str, Any]]], tag: str) -> tuple[list[Any], dict[str, str]]:
    """Half the threads through the Telegram importer, half through the WhatsApp one (formats in turn).
    Returns the records and record id -> oasst2 message id."""
    recs: list[Any] = []
    origin: dict[str, str] = {}
    tg = [t for i, t in enumerate(ths) if i % 2 == 0]
    res = import_bytes(
        "result.json", json.dumps(as_telegram(tg), ensure_ascii=False).encode(), ImportContext(OWNER_ID, f"{tag}/tg")
    )
    for r in res.records:
        origin[r.id] = str(tg[int(r.source.loc["chat"]) - 1][int(r.source.loc["message"]) - 1]["message_id"])
    recs += res.records
    for k, t in enumerate(t for i, t in enumerate(ths) if i % 2 == 1):
        fmt = FORMATS[k % len(FORMATS)]
        res = import_bytes(
            "chat.txt", as_whatsapp(t, fmt).encode(), ImportContext(None, f"{tag}/wa/{k}", (OWNER_NAME,))
        )
        for r in res.records:
            origin[r.id] = str(t[int(r.source.loc["message"])]["message_id"])
        recs += res.records
    return recs, origin


def _examples(
    ths: Sequence[Sequence[dict[str, Any]]], tag: str, seed: int
) -> tuple[list[Example], dict[str, str], dict[str, Any]]:
    recs, origin = _records(ths, tag)
    ds = build_dataset(recs, BuildConfig(seed=seed, min_tokens=1, window=4, holdout_frac=0.02, min_holdout=1))
    return [*ds.train, *ds.holdout], origin, ds.manifest["funnel"]


def _general(n: int, seed: int, ok: Any) -> list[Example]:
    out: list[Example] = []
    for lang, code in LANGS:
        rows = belebele(code)
        order = random.Random(seed).sample(range(len(rows)), len(rows))  # noqa: S311
        got = []
        for i in order:
            e = Example(
                "anchor",
                lang,
                (Msg("user", "Продолжи текст.", False), Msg("assistant", rows[i]["flores_passage"][:200], True)),
                (f"belebele:{code}:{i}",),
            )  # type: ignore[arg-type]
            if ok(e):
                got.append(e)
            if len(got) == n:
                break
        out += got
    return out


def _boot(xs: list[float], seed: int, n: int = 4000) -> list[float]:
    rng = random.Random(seed)  # noqa: S311
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n)]]


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=2, choices=(1, 2, 4, 8), help="divides the 8 examples of a step; same gradient, less memory")
    ap.add_argument("--n-train", type=int, default=480, help="training examples per arm (equal in every arm)")
    ap.add_argument("--n-test", type=int, default=160)
    ap.add_argument("--general-n", type=int, default=40, help="Belebele passages per language")
    ap.add_argument("--test-frac", type=float, default=0.15)
    args = ap.parse_args(argv)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    tpl = template_for(cand.family)
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    pad = tok.pad_token_id or 0
    fits = lambda e: encode_example(e, enc, tpl, args.max_len) is not None  # noqa: E731

    rows = [r for r in load_oasst2(CACHE) if r.get("lang") == "ru"]
    aud = audit(rows, "ru")
    in_test = lambda t: tree_bucket(str(t[0]["message_tree_id"]), args.seed) < args.test_frac  # noqa: E731
    clean_th = threads(rows, aud.clean)
    all_th = threads(rows, [r["message_id"] for r in rows])
    test_ex, _, test_funnel = _examples([t for t in clean_th if in_test(t)], "test", args.seed)
    pools: dict[str, list[Example]] = {}
    funnels: dict[str, Any] = {"test": test_funnel}
    clean_ex, _, funnels["clean"] = _examples([t for t in clean_th if not in_test(t)], "clean", args.seed)
    unf_ex, origin, funnels["unfiltered"] = _examples([t for t in all_th if not in_test(t)], "unfiltered", args.seed)
    pools["clean"], pools["unfiltered"] = clean_ex, unf_ex
    pools["rejected"] = [e for e in unf_ex if aud.reasons.get(origin.get(e.source_ref[-1], ""), [])]
    pools = {k: [e for e in v if fits(e)] for k, v in pools.items()}
    n_train = min(args.n_train, *(len(v) for v in pools.values()))
    train = {k: random.Random(args.seed).sample(v, n_train) for k, v in pools.items()}  # noqa: S311
    test = random.Random(args.seed + 1).sample(test_fit := [e for e in test_ex if fits(e)], min(args.n_test, len(test_fit)))  # noqa: S311
    test_targets = {e.messages[-1].content for e in test}
    leak = {k: sum(e.messages[-1].content in test_targets for e in v) for k, v in train.items()}
    general = _general(args.general_n, args.seed, fits)
    rej_reasons: dict[str, int] = {}
    for e in train["rejected"]:
        for x in aud.reasons[origin[e.source_ref[-1]]]:
            rej_reasons[x] = rej_reasons.get(x, 0) + 1

    def per_example(model: Any, exs: list[Example]) -> list[float]:
        return [evaluate_nll(model, [e], enc, tpl, args.max_len, batch=1, pad_id=pad) for e in exs]

    t0 = time.time()
    base = load_base(args.model, cand.revision, torch.float32)
    base_test, base_gen = per_example(base, test), per_example(base, general)
    del base
    runs: dict[str, list[dict[str, Any]]] = {k: [] for k in ARMS}
    for arm in ARMS:
        for k in range(args.seeds):
            recipe = LoraRecipe.legacy(
                seed=args.seed + k, max_len=args.max_len, micro_batch=args.micro_batch, grad_accum=8 // args.micro_batch, max_steps=args.steps, epochs=3
            )
            t1 = time.time()
            res = train_lora(load_base(args.model, cand.revision, torch.float32), train[arm], enc, tpl, recipe, pad)
            tt, tg = per_example(res.model, test), per_example(res.model, general)
            runs[arm].append({"seed": args.seed + k, "steps": res.steps, "tokens": res.tokens_trained, "loss_first": res.losses[0], "loss_last": res.losses[-1],
                              "losses": list(res.losses), "test_delta": [a - b for a, b in zip(tt, base_test, strict=True)],
                              "general_delta": [a - b for a, b in zip(tg, base_gen, strict=True)], "wall_s": time.time() - t1})  # fmt: skip
            print(
                f"[w6] {arm} seed {args.seed + k}: Δtest {statistics.fmean(runs[arm][-1]['test_delta']):+.4f} Δgen {statistics.fmean(runs[arm][-1]['general_delta']):+.4f} ({time.time() - t1:.0f}s)",
                flush=True,
            )  # noqa: T201
            del res
    nt, ng = len(test), len(general)
    per_ex = {a: [statistics.fmean(r["test_delta"][i] for r in runs[a]) for i in range(nt)] for a in ARMS}
    per_gen = {a: [statistics.fmean(r["general_delta"][i] for r in runs[a]) for i in range(ng)] for a in ARMS}
    gen_idx = {lang: [i for i, e in enumerate(general) if e.lang == lang] for lang, _ in LANGS}
    summary = {
        a: {"test_delta_mean": statistics.fmean(per_ex[a]), "test_delta_ci95": _boot(per_ex[a], args.seed),
            "test_delta_per_seed": [statistics.fmean(r["test_delta"]) for r in runs[a]],
            "general_delta_mean": statistics.fmean(per_gen[a]), "general_delta_ci95": _boot(per_gen[a], args.seed),
            "general_delta_by_lang": {lang: statistics.fmean(per_gen[a][i] for i in idx) for lang, idx in gen_idx.items()},
            "general_delta_rel_pct": 100 * statistics.fmean(per_gen[a]) / statistics.fmean(base_gen)}
        for a in ARMS
    }  # fmt: skip
    paired = {f"clean_minus_{a}": {"mean": statistics.fmean(c - o for c, o in zip(per_ex["clean"], per_ex[a], strict=True)),
                                   "ci95": _boot([c - o for c, o in zip(per_ex["clean"], per_ex[a], strict=True)], args.seed),
                                   "clean_better_examples": sum(c < o for c, o in zip(per_ex["clean"], per_ex[a], strict=True)), "n": nt}
              for a in ARMS if a != "clean"}  # fmt: skip
    metrics = {
        "model": args.model, "revision": cand.revision, "n_train_per_arm": n_train, "pool_sizes": {k: len(v) for k, v in pools.items()},
        "n_test": nt, "n_general": ng, "test_target_in_train": leak, "rejected_arm_reasons": dict(sorted(rej_reasons.items())),
        "funnels": funnels, "train_target_chars_median": {k: statistics.median(len(e.messages[-1].content) for e in v) for k, v in train.items()},
        "base_test_nll": statistics.fmean(base_test), "base_general_nll": statistics.fmean(base_gen),
        "base_general_nll_by_lang": {lang: statistics.fmean(base_gen[i] for i in idx) for lang, idx in gen_idx.items()},
        "summary": summary, "paired": paired, "per_example_test_delta": per_ex,
        "runs": {a: [{k: v for k, v in r.items() if not k.endswith("_delta")} for r in rs] for a, rs in runs.items()},
        "wall_s": time.time() - t0,
    }  # fmt: skip
    lines = [f"- equal training: {n_train} examples × {args.steps} steps × {args.seeds} seeds per arm; test {nt} examples from held-out trees; test targets seen in training: {leak}",
             "| arm | Δ test NLL [95% CI] | Δ general NLL [95% CI] | ru / kk | rel % |", "|---|---|---|---|---|"]  # fmt: skip
    for a in ARMS:
        s = summary[a]
        lines.append(f"| {a} | {s['test_delta_mean']:+.4f} [{s['test_delta_ci95'][0]:+.4f}; {s['test_delta_ci95'][1]:+.4f}] | {s['general_delta_mean']:+.4f} "
                     f"[{s['general_delta_ci95'][0]:+.4f}; {s['general_delta_ci95'][1]:+.4f}] | {s['general_delta_by_lang']['ru']:+.4f} / {s['general_delta_by_lang']['kk']:+.4f} | {s['general_delta_rel_pct']:+.2f} |")  # fmt: skip
    for k, v in paired.items():
        lines.append(
            f"- {k}: {v['mean']:+.4f} [{v['ci95'][0]:+.4f}; {v['ci95'][1]:+.4f}], clean better on {v['clean_better_examples']}/{v['n']} test examples"
        )
    out = write_run({"suite": "w6/chat_lora", **vars(args)}, metrics, "\n".join(lines))
    print(out)  # noqa: T201


if __name__ == "__main__":
    main()
