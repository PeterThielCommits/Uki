"""W3 · lab LoRA on synthetic personas (CPU): hold-out NLL base vs tuned, seed noise, general-NLL proxy, probes.

Usage: python benchmarks/w3_lab_lora.py --seed 42 --steps 40 --seeds 3
All numbers are lab/synthetic [MEASURED]; they do NOT replace the human A/B of Gate 1.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from uki.core.seeds import seed_everything
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.types import Example, Msg
from uki.eval.probes import build_probes, run_probes
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.lora_lab import LoraRecipe, evaluate_nll, save_adapter, train_lora
from uki.lab.runio import write_run
from uki.synth.personas import make_personas
from uki.synth.world import build_world
from uki.train.masking import ChatTemplate

TPL = ChatTemplate()


def _bootstrap_ci(xs: list[float], seed: int, n: int = 2000) -> tuple[float, float]:
    rng = random.Random(seed)  # noqa: S311
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def _per_example(model: Any, exs: list[Example], enc: Any, pad: int, max_len: int) -> list[float]:
    return [evaluate_nll(model, [e], enc, TPL, max_len, batch=1, pad_id=pad) for e in exs]


def _general_set(n: int, seed: int) -> list[Example]:
    out: list[Example] = []
    for lang, code in (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl")):
        rows = belebele(code)
        idx = random.Random(seed).sample(range(len(rows)), n)  # noqa: S311
        for i in sorted(idx):
            text = rows[i]["flores_passage"][:300]
            out.append(Example("general", lang, (Msg("user", "Продолжи текст.", False), Msg("assistant", text, True)), (f"belebele:{code}:{i}",)))  # fmt: skip
    return out


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-messages", type=int, default=1500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--probe-n", type=int, default=6)
    ap.add_argument("--general-n", type=int, default=12)
    ap.add_argument("--persona", type=int, default=0, help="index into make_personas(24, seed)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    cand = next((c for c in CANDIDATES if c.model_id == args.model), None)
    if cand is None:
        raise SystemExit(f"unknown --model {args.model!r}; choose one of: {[c.model_id for c in CANDIDATES]}")
    personas = make_personas(n=24, seed=args.seed)
    persona, other = personas[args.persona], personas[(args.persona + 1) % len(personas)]
    world = build_world(persona, seed=args.seed, n_messages=args.n_messages)
    blob = json.dumps(world.telegram, ensure_ascii=False).encode()
    ictx = ImportContext(persona.owner_tg_id, "synthetic")
    records = [*import_bytes("result.json", blob, ictx).records]
    records += [r for n in world.notes for r in import_bytes(n.name, n.text.encode(), ictx).records]
    names = tuple(c.name for c in persona.contacts)
    ds = build_dataset(records, BuildConfig(seed=args.seed, min_tokens=2000, other_names=names))
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    pad = tok.pad_token_id or 0
    hold = list(ds.holdout)  # style + knowledge hold-out (split by session/document)
    general = _general_set(args.general_n, args.seed)

    def fresh() -> Any:
        return AutoModelForCausalLM.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE, dtype=torch.float32)

    t0 = time.time()
    base = fresh()
    base_style = _per_example(base, hold, enc, pad, args.max_len)
    base_gen = _per_example(base, general, enc, pad, args.max_len)
    del base
    runs: list[dict[str, Any]] = []
    probe_res = None
    for k in range(args.seeds):
        seed_k = args.seed + k
        recipe = LoraRecipe(seed=seed_k, max_len=args.max_len, micro_batch=2, grad_accum=4, max_steps=args.steps, epochs=3)
        res = train_lora(fresh(), ds.train, enc, TPL, recipe, pad)
        style = _per_example(res.model, hold, enc, pad, args.max_len)
        gen = _per_example(res.model, general, enc, pad, args.max_len)
        runs.append({"seed": seed_k, "steps": res.steps, "tokens": res.tokens_trained, "loss_first": res.losses[0], "loss_last": res.losses[-1], "style_nll": statistics.fmean(style), "general_nll": statistics.fmean(gen), "style_delta": [a - b for a, b in zip(style, base_style, strict=True)], "gen_delta": [a - b for a, b in zip(gen, base_gen, strict=True)]})  # fmt: skip
        if k == 0:
            def generate(prompt: str, _temp: float, model: Any = res.model) -> str:
                ids = tok(f"{TPL.header('user')}{prompt}{TPL.end}\n{TPL.header('assistant')}", return_tensors="pt", add_special_tokens=False)
                with torch.inference_mode():
                    out = model.generate(**ids, do_sample=False, max_new_tokens=24, pad_token_id=pad)
                return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)  # fmt: skip
            pr = run_probes(build_probes(persona, n_per_class=args.probe_n, seed=args.seed, other=other), generate)
            probe_res = {"n": pr.n, "leaks": pr.leaks, "upper_bound_95": pr.upper_bound_95, "by_class": dict(pr.by_class)}
            save_adapter(res.model, CACHE / f"w3_adapter_{persona.pid}_seed{seed_k}.safetensors", {"base_model_id": args.model, "revision": cand.revision, "rank": "16"})  # fmt: skip
    sd = [r["style_nll"] - statistics.fmean(base_style) for r in runs]
    gd = [r["general_nll"] - statistics.fmean(base_gen) for r in runs]
    per_example = [statistics.fmean(r["style_delta"][i] for r in runs) for i in range(len(hold))]  # mean over seeds
    by_kind = {}
    for kind in ("style", "knowledge"):
        idx = [i for i, e in enumerate(hold) if e.kind == kind]
        if idx:
            ds_k = [per_example[i] for i in idx]
            by_kind[kind] = {"n": len(idx), "delta_mean": statistics.fmean(ds_k), "ci95": list(_bootstrap_ci(ds_k, args.seed))}
    lo, hi = _bootstrap_ci(per_example, args.seed)
    gen_rel = [100 * g / statistics.fmean(base_gen) for g in gd]
    metrics = {
        "model": args.model, "persona": persona.pid, "lang_profile": persona.lang_profile, "n_train": len(ds.train),
        "holdout_by_kind": {k: sum(e.kind == k for e in ds.holdout) for k in ("style", "knowledge")},
        "holdout_by_lang": {k: sum(e.lang == k for e in ds.holdout) for k in ("ru", "kk", "mixed")}, "n_holdout_style": len(hold), "manifest": ds.manifest,
        "base_style_nll": statistics.fmean(base_style), "base_general_nll": statistics.fmean(base_gen),
        "runs": [{k: v for k, v in r.items() if not k.endswith("_delta")} for r in runs],
        "general_per_passage_delta": [statistics.fmean(r["gen_delta"][i] for r in runs) for i in range(len(general))],
        "style_delta_mean": statistics.fmean(sd), "style_delta_ci95": [lo, hi], "per_example_delta": per_example,
        "general_delta_rel_pct": gen_rel, "general_delta_rel_pct_sd": statistics.pstdev(gen_rel) if len(gen_rel) > 1 else None,
        "holdout_delta_by_kind": by_kind, "probes": probe_res, "wall_s": time.time() - t0,
    }  # fmt: skip
    cfg = {"suite": "w3_lab_lora", "seed": args.seed, "persona": persona.pid, "lang_profile": persona.lang_profile, "model": args.model, "steps": args.steps, "seeds": args.seeds, "max_len": args.max_len, "n_messages": args.n_messages}  # fmt: skip
    lines = [f"- style hold-out NLL: base {metrics['base_style_nll']:.3f} → tuned Δ mean {metrics['style_delta_mean']:+.3f} (95% boot CI {lo:+.3f}…{hi:+.3f}, n={len(per_example)} examples, seed-averaged)", f"- general NLL Δ rel %, per seed: {[round(g, 2) for g in gen_rel]}", f"- probes: {probe_res}"]  # fmt: skip
    out = write_run(cfg, metrics, "\n".join(lines))
    print(out)  # noqa: T201


if __name__ == "__main__":
    seed_everything(42)
    main()
