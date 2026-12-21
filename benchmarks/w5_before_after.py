"""W5 · [LAB] data for the "before / after" screen on a real model: base vs tonight's adapter on the night's hold-out.

One night with Qwen3-0.6B on a synthetic persona (same setup as `w4_night_real.py`), then, for every hold-out
example, the greedy answer of the base model (adapter scale 0) and of the trained adapter (scale 1) to the last
interlocutor message. Closeness to the owner's style = cosine of character 3-gram profiles against the owner's own
hold-out replies (never trained on). Guard is NOT evaluated here (it is measured in w4); the night therefore rolls
back by design and only the trained weights are used. CPU. Lab numbers do NOT replace the human A/B of Gate 1.
Usage: python benchmarks/w5_before_after.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.devices.plan import NightPlan
from uki.eval.before_after import build_cards, summarize
from uki.eval.guard import GuardMetrics
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE
from uki.lab.families import template_for
from uki.lab.lora_lab import load_base, set_adapter_scale
from uki.lab.night_model import LabModelSpec, MaskedLoraBackend, hf_generate, night_backend
from uki.lab.reread import compare_reread
from uki.lab.runio import write_run
from uki.runtime import nightio
from uki.runtime.adapters import BaseSpec, LoraSpec
from uki.runtime.pipeline import NightConfig, NightDeps, run_night
from uki.runtime.power import PowerSnapshot
from uki.synth.personas import make_personas
from uki.synth.world import build_world

OK = PowerSnapshot(charging=True, user_idle=True, battery_pct=80, low_power_mode=False, free_storage_gb=10,
                   in_window=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--persona", type=int, default=0)
    ap.add_argument("--n-messages", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--cards", type=int, default=24)
    ap.add_argument("--reread", action="store_true", help="compare single vs repeated input on the same adapter")
    args = ap.parse_args()
    if args.reread and args.max_len <= args.max_new:
        ap.error("--reread needs --max-len > --max-new")
    seed_everything(args.seed)
    torch.set_num_threads(4)
    t0 = time.time()
    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    tpl, pad = template_for(cand.family), tok.pad_token_id or 0
    spec = LabModelSpec(load=lambda: load_base(args.model, cand.revision, torch.float32),
                        encode=lambda s: tok(s, add_special_tokens=False)["input_ids"], tpl=tpl, pad_id=pad,
                        max_len=args.max_len, rank=args.rank, lr=args.lr, batch=args.batch, seed=args.seed)  # fmt: skip
    persona = make_personas(24, args.seed)[args.persona]
    world = build_world(persona, seed=args.seed, n_messages=args.n_messages)
    inbox = [("result.json", json.dumps(world.telegram, ensure_ascii=False).encode())]
    inbox += [(n.name, n.text.encode()) for n in world.notes]
    got: dict[str, Any] = {}

    def capture(w: bytes, _s: float, h: Path) -> GuardMetrics:
        got.setdefault("weights", w)
        got.setdefault("holdout", [nightio.example_from(r) for r in nightio.read_jsonl(h)])
        return GuardMetrics(0.0)  # not evaluated here: unmeasured metrics roll back (Guard is measured in w4)

    with tempfile.TemporaryDirectory() as td:
        cfg = NightConfig(root=Path(td), owner_id=persona.owner_tg_id, other_names=tuple(c.name for c in persona.contacts),
                          salt=b"lab-salt-" * 4, adapter_key=b"lab-key-" * 4,
                          base=BaseSpec(args.model, cand.revision, "hf-tokenizer", "fp32"),
                          lora=LoraSpec(args.rank, 2.0 * args.rank, ("auto",)), seed=args.seed, min_tokens=2000,
                          train_steps=args.steps, checkpoint_every_s=60.0)  # fmt: skip
        deps = NightDeps(inbox=lambda: inbox, power=lambda: OK,
                         planner=lambda tokens: NightPlan("train_local", "qwen3-0.6b", args.max_len, tokens),
                         backend=night_backend(spec), backend_name="peft-lora-cpu", evaluate=capture, clock=time.time)  # fmt: skip
        rep = run_night(cfg, deps, "w5-n1")
    if "weights" not in got:
        raise SystemExit(f"night did not reach GUARD: {rep}")
    be = MaskedLoraBackend(spec.load(), [], spec)
    be.restore(nightio.unpack(got["weights"]))
    model, gen = be.model.eval(), hf_generate(tok, tpl, pad, args.max_new)
    hold = got["holdout"]
    pairs = [(next(m.content for m in reversed(e.messages) if m.role == "user"),
              next(m.content for m in reversed(e.messages) if m.train)) for e in hold
             if any(m.role == "user" for m in e.messages) and any(m.train for m in e.messages)][: args.cards]  # fmt: skip

    def at(scale: float):  # noqa: ANN202
        def answer(prompt: str) -> str:
            set_adapter_scale(model, scale)
            return gen(model, prompt).strip()

        return answer

    prompts = [p for p, _ in pairs]
    replies = [m.content for e in hold for m in e.messages if m.train]
    tuned = cache(at(1.0)) if args.reread else at(1.0)
    cards, dropped = build_cards(prompts, replies, at(0.0), tuned)
    reread = None
    if args.reread:
        reread = compare_reread(
            prompts,
            replies,
            tuned,
            lambda p: len(spec.encode(tpl.prompt(p))),
            budget=args.max_len - args.max_new,
            seed=args.seed,
        )
    summ = summarize(cards, dropped, seed=args.seed)
    metrics = {"model": args.model, "night": rep, "summary": asdict(summ), "n_holdout": len(hold),
               "cards": [{**asdict(c), "style_delta": c.style_delta} for c in cards], "wall_s": round(time.time() - t0)}  # fmt: skip
    show = sorted(cards, key=lambda c: -c.style_delta)[:3]
    md = "\n".join([
        f"[LAB] before/after on {args.model}, persona p{args.persona:02d} (synthetic), {args.steps} steps, {next(model.parameters()).device}.", "",
        f"Cards {summ.cards} (dropped for secrets {summ.dropped_pii}); personal answer closer to the owner's style in "
        f"{summ.tuned_closer}/{summ.cards}; mean Δ style cosine {summ.mean_delta} [bootstrap 95% CI {summ.ci95}].",
        f"Distinct answers among {summ.cards} cards: base {summ.distinct_base}, Uki {summ.distinct_tuned} "
        "(few distinct answers = the adapter repeats a stock phrase; the style score alone would hide it).", "",
        "Examples (largest Δ; synthetic persona, PII-masked):", "",
        *[f"- prompt: {c.prompt!r}\n  - base: {c.base!r} (style {c.style_base:.3f})\n  - Uki: {c.tuned!r} "
          f"(style {c.style_tuned:.3f})" for c in show],
    ])  # fmt: skip
    if reread is not None:
        metrics["reread"] = reread
        stats = reread["summary"]
        md += (
            f"\n\nRepeated vs single input, same adapter: {stats['cards']} pairs, "
            f"mean Δ style cosine {stats['mean_delta']} [95% CI {stats['ci95']}]. "
            f"Input tokens {reread['single_tokens']} → {reread['double_tokens']}. "
            f"Skipped for budget: {reread['skipped_budget']}, blank: {reread['skipped_blank']}."
        )
    print(write_run({"suite": "w5_before_after", **vars(args)}, metrics, md))


if __name__ == "__main__":
    main()
