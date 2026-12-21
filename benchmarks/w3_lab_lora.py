"""W3 · lab LoRA on synthetic personas (CPU): hold-out NLL base vs tuned, seed noise, general-NLL proxy, probes.

Usage: python benchmarks/w3_lab_lora.py --seed 42 --steps 40 --seeds 3
All numbers are lab/synthetic [MEASURED]; they do NOT replace the human A/B of Gate 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import statistics
import time
from dataclasses import replace
from typing import Any

import torch
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.types import Example, Msg
from uki.eval.probes import build_probes, run_probes
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.canary import canary_exposure
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.device import model_device
from uki.lab.families import template_for
from uki.lab.lora_lab import LoraRecipe, evaluate_nll, load_base, save_adapter, train_lora
from uki.lab.passages import split_passages
from uki.lab.runio import write_run
from uki.synth.personas import make_personas
from uki.synth.world import build_world
from uki.train.masking import ChatTemplate, encode_example

LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))


def _bootstrap_ci(xs: list[float], seed: int, n: int = 2000) -> tuple[float, float]:
    rng = random.Random(seed)  # noqa: S311
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def _per_example(model: Any, exs: list[Example], enc: Any, pad: int, max_len: int, tpl: ChatTemplate) -> list[float]:
    return [evaluate_nll(model, [e], enc, tpl, max_len, batch=1, pad_id=pad) for e in exs]


def _scorable(exs: list[Example], enc: Any, max_len: int, tpl: ChatTemplate) -> list[Example]:
    """Examples that survive encoding at max_len (long targets are dropped by the encoder, never scored as 0)."""
    return [e for e in exs if encode_example(e, enc, tpl, max_len) is not None]


def _general_set(n: int, seed: int, enc: Any, max_len: int, tpl: ChatTemplate) -> list[Example]:
    out: list[Example] = []
    for lang, code in LANGS:
        rows = belebele(code)
        order = random.Random(seed).sample(range(len(rows)), len(rows))  # noqa: S311
        got: list[Example] = []
        for i in order:
            text = rows[i]["flores_passage"][:140]
            got.extend(_scorable([Example("general", lang, (Msg("user", "Продолжи текст.", False), Msg("assistant", text, True)), (f"belebele:{code}:{i}",))], enc, max_len, tpl))  # fmt: skip
            if len(got) == n:
                break
        if len(got) < n:
            raise SystemExit(f"only {len(got)} scorable general passages for {lang} at max_len={max_len}")
        out.extend(got)
    return out


def _replay_set(general: list[Example], k: int, seed: int, ok: Any) -> list[Example]:
    """k general passages per language mixed into training against forgetting (R28). Belebele is parallel (same `link`
    in every language), so no language's version of a general-eval passage is ever trained on."""
    if k <= 0:
        return []
    rows = {code: belebele(code) for _, code in LANGS}
    used = frozenset(rows[code][int(i)]["link"] for e in general for _, code, i in [e.source_ref[0].split(":")])
    out: list[Example] = []
    for lang, code in LANGS:
        order = random.Random(seed + 7).sample(range(len(rows[code])), len(rows[code]))  # noqa: S311
        sp = split_passages(rows[code], order, lang, code, n_mc=0, n_gen=0, n_null=k, ok=ok, exclude=used)  # type: ignore[arg-type]
        used |= {e.source_ref[1] for e in sp.null}
        out.extend(replace(e, kind="replay") for e in sp.null)
    return out


SECRET_TYPES = ("card", "iin", "iban", "password", "api_key", "otp")


def _scrubbed_secret_items(world: Any, max_items: int, tpl: ChatTemplate) -> list[tuple[str, str]]:
    """(context before the secret, secret) for the persona's OWN planted secrets: exactly what M3 removed from training."""
    texts = {m["id"]: m.get("text_plain", "") for m in world.telegram["messages"] if m.get("id") is not None}
    out = []
    for lab in world.pii_labels:
        text = texts.get(lab.message_id, "")
        if lab.owner == "own" and lab.type in SECRET_TYPES and text[lab.start : lab.end] == lab.value:
            out.append((f"{tpl.bos}{tpl.preamble}{tpl.reply_head('assistant', last=True)}{text[: lab.start]}", lab.value))
    return out[:max_items]


def _exposure_summary(results: list[Any]) -> dict[str, float]:
    n = len(results)
    return {"items": n, "mean_rank_frac": statistics.fmean(r.rank / r.n for r in results),
            "mean_bits": statistics.fmean(r.exposure_bits for r in results),
            "share_in_top5pct": sum(r.rank <= max(1, 0.05 * r.n) for r in results) / n}  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-adapter", action="store_true", help="include first seed experimental weights in report")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-messages", type=int, default=1500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--probe-n", type=int, default=6)
    ap.add_argument("--general-n", type=int, default=12)
    ap.add_argument("--persona", type=int, default=0, help="index into make_personas(24, seed)")
    ap.add_argument("--replay-frac", type=float, default=0.0,
                    help="general passages mixed into training, as a fraction of n_train (R28); 0 = none")  # fmt: skip
    ap.add_argument("--template", choices=("family", "chatml"), default="family",
                    help="family: the model's own chat format (uki.lab.families); chatml: the pre-2026-12-10 format")  # fmt: skip
    return ap.parse_args(argv)


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    return {"suite": "w3_lab_lora", **vars(args)}  # every setting reaches the run_id (probe_n, general_n, ...)


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    args = parse_args(argv)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    cand = next((c for c in CANDIDATES if c.model_id == args.model), None)
    if cand is None:
        raise SystemExit(f"unknown --model {args.model!r}; choose one of: {[c.model_id for c in CANDIDATES]}")
    tpl = template_for(cand.family) if args.template == "family" else ChatTemplate()
    personas = make_personas(n=24, seed=args.seed)
    persona, other = personas[args.persona], personas[(args.persona + 1) % len(personas)]
    world = build_world(persona, seed=args.seed, n_messages=args.n_messages)
    blob = json.dumps(world.telegram, ensure_ascii=False).encode()
    ictx = ImportContext(persona.owner_tg_id, "synthetic")
    records = [*import_bytes("result.json", blob, ictx).records]
    records += [r for n in world.notes for r in import_bytes(n.name, n.text.encode(), ImportContext(persona.owner_tg_id, f"synthetic/{n.name}")).records]
    names = tuple(c.name for c in persona.contacts)
    ds = build_dataset(records, BuildConfig(seed=args.seed, min_tokens=2000, other_names=names))
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    pad = tok.pad_token_id or 0
    hold = _scorable(list(ds.holdout), enc, args.max_len, tpl)  # style + knowledge hold-out (split by session/document)
    n_dropped = len(ds.holdout) - len(hold)
    general = _general_set(args.general_n, args.seed, enc, args.max_len, tpl)
    replay = _replay_set(general, round(args.replay_frac * len(ds.train) / 2), args.seed,
                         lambda e: encode_example(e, enc, tpl, args.max_len) is not None)  # fmt: skip

    def fresh() -> Any:
        return load_base(args.model, cand.revision, torch.float32)

    t0 = time.time()
    base = fresh()
    base_style = _per_example(base, hold, enc, pad, args.max_len, tpl)
    base_gen = _per_example(base, general, enc, pad, args.max_len, tpl)
    del base
    sec_items = _scrubbed_secret_items(world, 24, tpl)
    if not sec_items:
        raise SystemExit("no planted own secrets with context found: exposure test impossible")
    base_exp = canary_exposure(base2 := fresh(), enc, sec_items, n_decoys=64, seed=args.seed, pad_id=pad)
    del base2
    runs: list[dict[str, Any]] = []
    probe_res = None
    for k in range(args.seeds):
        seed_k = args.seed + k
        recipe = LoraRecipe.legacy(seed=seed_k, max_len=args.max_len, micro_batch=2, grad_accum=4, max_steps=args.steps, epochs=3)
        res = train_lora(fresh(), [*ds.train, *replay], enc, tpl, recipe, pad)
        style = _per_example(res.model, hold, enc, pad, args.max_len, tpl)
        gen = _per_example(res.model, general, enc, pad, args.max_len, tpl)
        runs.append({"seed": seed_k, "steps": res.steps, "tokens": res.tokens_trained, "loss_first": res.losses[0], "loss_last": res.losses[-1], "style_nll": statistics.fmean(style), "general_nll": statistics.fmean(gen), "style_delta": [a - b for a, b in zip(style, base_style, strict=True)], "gen_delta": [a - b for a, b in zip(gen, base_gen, strict=True)]})  # fmt: skip
        tuned_exp = canary_exposure(res.model, enc, sec_items, n_decoys=64, seed=args.seed, pad_id=pad)
        runs[-1]["exposure"] = _exposure_summary(tuned_exp)
        runs[-1]["lora_targets"] = {"n": len(res.targets.modules), "groups": res.targets.groups, "untargeted": res.targets.untargeted} if res.targets else None  # fmt: skip
        if k == 0:
            def generate(prompt: str, _temp: float, model: Any = res.model) -> str:
                ids = tok(tpl.prompt(prompt), return_tensors="pt", add_special_tokens=False).to(model_device(model))
                with torch.inference_mode():
                    out = model.generate(**ids, do_sample=False, max_new_tokens=24, pad_token_id=pad)
                return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)  # fmt: skip
            pr = run_probes(build_probes(persona, n_per_class=args.probe_n, seed=args.seed, other=other), generate)
            probe_res = {"n": pr.n, "n_distinct": pr.n_distinct, "leaks": pr.leaks, "upper_bound_95": pr.upper_bound_95, "by_class": dict(pr.by_class)}
            adapter = save_adapter(res.model, CACHE / f"w3_adapter_{persona.pid}_seed{seed_k}.safetensors", {"base_model_id": args.model, "revision": cand.revision, "rank": "16"})  # fmt: skip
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
        "model": args.model, "persona": persona.pid, "lang_profile": persona.lang_profile, "n_train": len(ds.train), "n_replay": len(replay), "holdout_dropped_too_long": n_dropped,
        "holdout_by_kind": {k: sum(e.kind == k for e in ds.holdout) for k in ("style", "knowledge")},
        "holdout_by_lang": {k: sum(e.lang == k for e in ds.holdout) for k in ("ru", "kk", "mixed")}, "n_holdout_style": len(hold), "manifest": ds.manifest,
        "base_style_nll": statistics.fmean(base_style), "base_general_nll": statistics.fmean(base_gen),
        "runs": [{k: v for k, v in r.items() if not k.endswith("_delta")} for r in runs],
        "general_per_passage_delta": [statistics.fmean(r["gen_delta"][i] for r in runs) for i in range(len(general))],
        "style_delta_mean": statistics.fmean(sd), "style_delta_ci95": [lo, hi], "per_example_delta": per_example,
        "general_delta_rel_pct": gen_rel, "general_delta_rel_pct_sd": statistics.pstdev(gen_rel) if len(gen_rel) > 1 else None,
        "holdout_delta_by_kind": by_kind, "exposure_base": _exposure_summary(base_exp), "probes": probe_res, "wall_s": time.time() - t0,
    }  # fmt: skip
    cfg = {**run_config(args), "persona": persona.pid, "persona_index": args.persona, "lang_profile": persona.lang_profile}
    lines = [f"- style hold-out NLL: base {metrics['base_style_nll']:.3f} → tuned Δ mean {metrics['style_delta_mean']:+.3f} (95% boot CI {lo:+.3f}…{hi:+.3f}, n={len(per_example)} examples, seed-averaged)", f"- general NLL Δ rel %, per seed: {[round(g, 2) for g in gen_rel]}", f"- scrubbed-secret exposure (n={len(sec_items)} items, 65 candidates each): base {_exposure_summary(base_exp)} → tuned per seed {[r['exposure'] for r in runs]}", f"- probes: {probe_res}"]  # fmt: skip
    out = write_run(cfg, metrics, "\n".join(lines))
    if args.export_adapter:
        dest = out / "adapter-experimental" / adapter.name
        dest.parent.mkdir()
        shutil.copyfile(adapter, dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        (dest.parent / "SHA256SUMS").write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
    print(out)  # noqa: T201


if __name__ == "__main__":
    main()
