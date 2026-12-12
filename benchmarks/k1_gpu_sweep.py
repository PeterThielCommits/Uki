"""K1 · GPU sweep of the LoRA recipe (targets x rank x lr) on one synthetic persona, JSONL per run (PREREG K1-PREREG.md).

Usage (Kaggle T4): UKI_DEVICE=cuda PYTHONHASHSEED=42 python benchmarks/k1_gpu_sweep.py --persona 0 --out /kaggle/working/k1_p0.jsonl
One line per (recipe, seed) is appended as soon as the run ends, so a killed kernel loses at most one run; `--resume` skips
the lines already present. Numbers are lab/synthetic [MEASURED] and never replace Gate 1 / Gate 2.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from benchmarks.w3_lab_lora import _general_set, _per_example, _replay_set, _scorable
from uki.core.seeds import seed_everything
from uki.dataset.build import BuildConfig, build_dataset
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE
from uki.lab.device import lab_device
from uki.lab.families import lora_targets, template_for
from uki.lab.lora_lab import LoraRecipe, evaluate_nll, linear_module_names, load_base, train_lora
from uki.synth.personas import make_personas
from uki.synth.world import build_world
from uki.train.masking import encode_example

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
GROUPS = ("attn", "mlp", "all")
RANKS = (4, 8, 16, 32)
LRS = (1e-4, 3e-4)
CURVE = (5, 10, 20, 40)
CONTROL = ("all", 16, 1e-4)


def grid() -> list[tuple[str, int, float]]:
    return list(itertools.product(GROUPS, RANKS, LRS))


def select_targets(group: str, all_modules: tuple[str, ...]) -> tuple[str, ...]:
    """Decoder projections of a group; `all` is every auto-found projection (uki.lab.families)."""
    want = {"attn": ATTN, "mlp": MLP}.get(group)
    if want is None:
        return all_modules
    return tuple(m for m in all_modules if m.rsplit(".", 1)[-1] in want)


def adapter_bytes_fp16(model: Any) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) * 2


def build_persona(args: argparse.Namespace, tok: Any, tpl: Any) -> dict[str, Any]:
    personas = make_personas(n=24, seed=args.seed)
    persona = personas[args.persona]
    world = build_world(persona, seed=args.seed, n_messages=args.n_messages)
    blob = json.dumps(world.telegram, ensure_ascii=False).encode()
    ictx = ImportContext(persona.owner_tg_id, "synthetic")
    records = [*import_bytes("result.json", blob, ictx).records]
    records += [r for n in world.notes for r in import_bytes(n.name, n.text.encode(), ImportContext(persona.owner_tg_id, f"synthetic/{n.name}")).records]  # fmt: skip
    ds = build_dataset(records, BuildConfig(seed=args.seed, min_tokens=2000, other_names=tuple(c.name for c in persona.contacts)))
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    hold = _scorable(list(ds.holdout), enc, args.max_len, tpl)
    general = _general_set(args.general_n, args.seed, enc, args.max_len, tpl)
    replay = _replay_set(general, round(args.replay_frac * len(ds.train) / 2), args.seed,
                         lambda e: encode_example(e, enc, tpl, args.max_len) is not None)  # fmt: skip
    return {"persona": persona, "ds": ds, "enc": enc, "hold": hold, "general": general, "replay": replay}


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="data/split seed (as W3)")
    ap.add_argument("--run-seeds", type=int, nargs="+", default=[42, 43], help="training seeds")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--persona", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--n-messages", type=int, default=1500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--general-n", type=int, default=40)
    ap.add_argument("--replay-frac", type=float, default=0.2)
    ap.add_argument("--only-control", action="store_true", help="run just the control recipe (K1b uses its own seeds)")
    ap.add_argument("--recipes", default="", help="K1b: comma list like all-16-0.0001,attn-8-0.0003 instead of the grid")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    seed_everything(args.seed)
    dev = lab_device()
    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    tpl = template_for(cand.family)
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    pad = tok.pad_token_id or 0
    P = build_persona(args, tok, tpl)
    enc, hold, general, replay, ds = P["enc"], P["hold"], P["general"], P["replay"], P["ds"]
    train_set = [*ds.train, *replay]

    base = load_base(args.model, cand.revision, torch.float32)
    all_modules = lora_targets(linear_module_names(base)).modules
    base_style = _per_example(base, hold, enc, pad, args.max_len, tpl)
    base_gen = _per_example(base, general, enc, pad, args.max_len, tpl)
    base_style_mean, base_gen_mean = statistics.fmean(base_style), statistics.fmean(base_gen)
    base_tok = evaluate_nll(base, hold, enc, tpl, args.max_len, batch=8, pad_id=pad)  # token-weighted, for the curve
    del base
    meta = {"kind": "meta", "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "torch": torch.__version__, "persona": P["persona"].pid, "lang_profile": P["persona"].lang_profile,
            "n_train": len(ds.train), "n_replay": len(replay), "n_hold": len(hold), "n_general": len(general),
            "base_style_nll": base_style_mean, "base_general_nll": base_gen_mean, "args": {k: str(v) for k, v in vars(args).items()}}  # fmt: skip
    done: set[tuple[str, int, float, int]] = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text().splitlines():
            d = json.loads(line)
            if d.get("kind") == "run":
                done.add((d["group"], d["rank"], d["lr"], d["seed"]))
    else:
        args.out.write_text("")
    with args.out.open("a") as f:
        f.write(json.dumps(meta) + "\n")

    if args.recipes:
        recipes = [(g, int(r), float(lr)) for g, r, lr in (x.rsplit("-", 2) for x in args.recipes.split(","))]
    else:
        recipes = [CONTROL] if args.only_control else grid()
    for (group, rank, lr), seed_k in itertools.product(recipes, args.run_seeds):
        if (group, rank, lr, seed_k) in done:
            continue
        t_run = time.time()
        model = load_base(args.model, cand.revision, torch.float32)
        targets = select_targets(group, all_modules)
        recipe = LoraRecipe(rank=rank, alpha=2 * rank, lr=lr, seed=seed_k, max_len=args.max_len, micro_batch=2,
                            grad_accum=4, max_steps=args.steps, epochs=3, targets=targets)  # fmt: skip
        curve: dict[str, float] = {}

        def on_step(step: int, m: Any, curve: dict[str, float] = curve) -> None:
            if step in CURVE:  # token-weighted hold-out NLL minus the base's: the compute-vs-quality curve
                curve[str(step)] = evaluate_nll(m, hold, enc, tpl, args.max_len, batch=8, pad_id=pad) - base_tok

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        res = train_lora(model, train_set, enc, tpl, recipe, pad, on_step=on_step)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_s = time.time() - t0  # includes the 4 curve evaluations: identical for every recipe, so comparable
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else None
        style = _per_example(res.model, hold, enc, pad, args.max_len, tpl)
        gen = _per_example(res.model, general, enc, pad, args.max_len, tpl)
        n_train_params = sum(p.numel() for p in res.model.parameters() if p.requires_grad)
        row = {"kind": "run", "group": group, "rank": rank, "lr": lr, "seed": seed_k, "steps": res.steps,
               "tokens": res.tokens_trained, "n_targets": len(targets), "trainable_params": n_train_params,
               "adapter_fp16_mb": adapter_bytes_fp16(res.model) / 1e6, "optimizer_state_mb": n_train_params * 16 / 1e6,
               "train_s": train_s, "tokens_per_s": res.tokens_trained / max(train_s, 1e-9), "peak_gpu_gb": peak_gb,
               "curve_delta_tok_nll": curve, "loss_first": res.losses[0], "loss_last": res.losses[-1], "loss_curve": list(res.losses),
               "style_nll": statistics.fmean(style), "general_nll": statistics.fmean(gen),
               "style_delta": [a - b for a, b in zip(style, base_style, strict=True)],
               "general_delta_rel_pct": 100 * (statistics.fmean(gen) - base_gen_mean) / base_gen_mean,
               "wall_s": time.time() - t_run}  # fmt: skip
        del res, model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{group}-{rank}-{lr} s{seed_k}: style {row['style_nll'] - base_style_mean:+.3f} "
              f"gen {row['general_delta_rel_pct']:+.2f}% train {train_s:.1f}s params {n_train_params}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
