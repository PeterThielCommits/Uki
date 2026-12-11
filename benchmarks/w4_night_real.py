"""W4 · [LAB] one full night with a real language model: run_night → PEFT LoRA in TRAIN → every Guard metric measured.

Synthetic persona (Telegram export + notes) through ingest, PII scrub, dataset, plan, chunked training with
checkpoints, Guard (night hold-out NLL, Belebele ru/kk acc_norm, leakage probes, JSON validity, adapter restore) and
the signed adapter store. CPU. The plan is forced to `train_local`: no device has a measured throughput (Q1).
Lab numbers do NOT replace the human A/B of Gate 1. Usage: python benchmarks/w4_night_real.py --seed 42
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.devices.plan import NightPlan
from uki.eval.guard import GuardMetrics, GuardThresholds
from uki.eval.probes import build_probes
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.families import template_for
from uki.lab.lora_lab import load_base
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.night_model import EvalSuite, LabModelSpec, NightEvaluator, hf_generate, night_backend
from uki.lab.replay_pack import build_pack, write_pack
from uki.lab.runio import write_run
from uki.runtime.adapters import BaseSpec, LoraSpec
from uki.runtime.pipeline import NightConfig, NightDeps, run_night
from uki.runtime.power import PowerSnapshot
from uki.synth.personas import make_personas
from uki.synth.world import build_world

LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))
OK = PowerSnapshot(charging=True, user_idle=True, battery_pct=80, low_power_mode=False, free_storage_gb=10,
                   in_window=True)  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
    ap.add_argument("--mc-n", type=int, default=40)
    ap.add_argument("--probe-n", type=int, default=3)
    ap.add_argument("--replay-share", type=float, default=0.0, help="share of replay in train (ADR-0023); 0 = off")
    ap.add_argument("--replay-text", type=int, default=150, help="general passages per language in the pack")
    ap.add_argument("--replay-json", type=int, default=40, help="JSON-format items in the pack")
    ap.add_argument("--diversity-prompts", type=int, default=0, help="measure distinct answers on N hold-out prompts (R30); 0 = off")
    ap.add_argument("--min-distinct", type=float, default=None, help="Guard: tuned variety >= this share of the base's (needs --diversity-prompts)")
    ap.add_argument("--sigma-pp", type=float, default=1.27, help="run-to-run noise of general acc (W3 §11) -> tau")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    t0 = time.time()
    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    tpl, pad = template_for(cand.family), tok.pad_token_id or 0
    spec = LabModelSpec(load=lambda: load_base(args.model, cand.revision, torch.float32),
                        encode=lambda s: tok(s, add_special_tokens=False)["input_ids"], tpl=tpl, pad_id=pad,
                        max_len=args.max_len, rank=args.rank, lr=args.lr, batch=args.batch, seed=args.seed)  # fmt: skip
    personas = make_personas(24, args.seed)
    persona, other = personas[args.persona], personas[(args.persona + 1) % len(personas)]
    rows = {code: belebele(code) for _, code in LANGS}
    pick = random.Random(args.seed).sample(range(len(rows["rus_Cyrl"])), args.mc_n)  # noqa: S311
    general = {lang: belebele_items([rows[code][i] for i in pick]) for lang, code in LANGS}
    suite = EvalSuite(general=general, score_mc=lambda m, items: score_items(m, tok, list(items))["acc_norm"],
                      generate=hf_generate(tok, tpl, pad), probes=tuple(build_probes(persona, args.probe_n, args.seed, other)),
                      diversity_prompts=args.diversity_prompts)  # fmt: skip
    ev = NightEvaluator(spec, suite)
    base = ev.base_general()
    seen: list[dict[str, Any]] = []

    def evaluate(w: bytes, s: float, h: Path) -> GuardMetrics:
        m = ev(w, s, h)
        seen.append({"scale": s, **dataclasses.asdict(m)})
        return m

    world = build_world(persona, seed=args.seed, n_messages=args.n_messages)
    inbox = [("result.json", json.dumps(world.telegram, ensure_ascii=False).encode())]
    inbox += [(n.name, n.text.encode()) for n in world.notes]
    th = dataclasses.replace(GuardThresholds.from_noise(args.sigma_pp), min_distinct_ratio=args.min_distinct)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "device"
        pack_path = None
        if args.replay_share > 0:  # Guard's MC passages excluded in every language (Belebele is parallel by `link`)
            banned = {rows[code][i]["link"] for _, code in LANGS for i in pick}
            pack = build_pack({lang: rows[code] for lang, code in LANGS}, banned, args.replay_text, args.replay_json,
                              args.seed)  # fmt: skip
            pack_path = write_pack(Path(td) / "replay.jsonl", pack)
        cfg = NightConfig(root=root, owner_id=persona.owner_tg_id, other_names=tuple(c.name for c in persona.contacts),
                          salt=b"lab-salt-" * 4, adapter_key=b"lab-key-" * 4,
                          base=BaseSpec(args.model, cand.revision, "hf-tokenizer", "fp32"),
                          lora=LoraSpec(args.rank, 2.0 * args.rank, ("auto",)), seed=args.seed, min_tokens=2000,
                          train_steps=args.steps, checkpoint_every_s=60.0, thresholds=th,
                          prev_json_validity=base["json"], replay_path=pack_path,
                          replay_share=args.replay_share)  # fmt: skip
        deps = NightDeps(inbox=lambda: inbox, power=lambda: OK,
                         planner=lambda tokens: NightPlan("train_local", "qwen3-0.6b", args.max_len, tokens),
                         backend=night_backend(spec), backend_name="peft-lora-cpu", evaluate=evaluate, clock=time.time)  # fmt: skip
        rep = run_night(cfg, deps, "w4-n1")
        mpath, adir = root / "morning.json", root / "adapters"  # absent when the night stopped before REPORT
        morning = json.loads(mpath.read_text()) if mpath.exists() else {"decision": None, "scale": None, "reason": None}
        promoted = sorted(p.name for p in adir.iterdir() if p.is_dir()) if adir.exists() else []
    metrics = {"model": args.model, "report": rep, "morning": morning, "guard_by_scale": seen, "base": base,
               "tau_general_pp": th.tau_general_pp, "tau_sub_pp": th.tau_sub_pp, "adapters_on_disk": promoted,
               "wall_s": round(time.time() - t0)}  # fmt: skip
    cfg_out = {"suite": "w4_night_real", **vars(args)}
    lines = [f"| {g['scale']} | {g['personal_nll_delta']:+.3f} ± {g['noise_nll']:.3f} | {g['sub_deltas_pp']['ru']:+.1f} | "
             f"{g['sub_deltas_pp']['kk']:+.1f} | {g['probes_leak']} | {g['json_validity']:.2f} | {g['adapter_valid']} | "
             f"{'—' if g.get('distinct_ratio') is None else format(g['distinct_ratio'], '.2f')} |" for g in seen]  # fmt: skip
    md = "\n".join([
        f"[LAB] real-model night, {args.model}, persona p{args.persona:02d}, CPU, {args.steps} steps, forced train_local, "
        f"replay share {args.replay_share}.", "",
        f"Phases completed: {len(rep['completed'])}/10, abort: {rep['abort_reason']}, decision: {morning['decision']} "
        f"(scale {morning['scale']}, reason {morning['reason']}).", "",
        f"Base: acc_norm ru {base['acc']['ru']:.3f}, kk {base['acc']['kk']:.3f} (n={args.mc_n} each); JSON validity {base['json']:.2f}; "
        f"tau_general {th.tau_general_pp:.2f} pp, tau_sub {th.tau_sub_pp:.2f} pp.", "",
        "| scale | Δ hold-out NLL ± SE | Δ acc ru pp | Δ acc kk pp | probe leaks | JSON validity | adapter valid | distinct ratio |",
        "|---|---|---|---|---|---|---|---|", *lines, "",
        f"Counts: {json.dumps(rep['counts'], sort_keys=True)}", f"Phase minutes: {json.dumps(rep['phases_min'], sort_keys=True)}",
    ])  # fmt: skip
    print(write_run(cfg_out, metrics, md))


if __name__ == "__main__":
    main()
