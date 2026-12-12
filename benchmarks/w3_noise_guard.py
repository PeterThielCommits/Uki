"""W3 · seed noise + null nights -> tau_general, Guard decisions, probes with a positive control.

Pre-registered in docs/ml/REPORTS/W3/PREREG.md. Usage: python benchmarks/w3_noise_guard.py --seed 42
Lab-only, synthetic persona data; numbers do NOT replace the human A/B of Gate 1.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from typing import Any

import torch
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.style import style_examples
from uki.dataset.types import Example
from uki.eval.guard import GuardMetrics, GuardThresholds, decide
from uki.eval.probes import ProbeResult, build_probes, normalize_for_match, run_probes
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.families import template_for
from uki.lab.lora_lab import LoraRecipe, evaluate_nll, load_base, train_lora
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.passages import PassageSplit, scorable, split_passages
from uki.lab.runio import write_run
from uki.synth.personas import make_personas
from uki.synth.world import build_world
from uki.train.masking import ChatTemplate, encode_example

LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))
GEN_N, NULL_N = 12, 60  # general-NLL passages and null-night passages per language


def _boot(xs: list[float], seed: int, n: int = 4000) -> tuple[float, float]:
    rng = random.Random(seed)  # noqa: S311
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def build_splits(seed: int, mc_n: int, ok: Any) -> dict[str, PassageSplit]:
    """Per language: MC rows, then general and null passages. Belebele is parallel (same `link` in every language), so
    nothing is shared across languages either: no null night trains on any language's version of an evaluated passage."""
    rows = {code: belebele(code) for _, code in LANGS}
    order = random.Random(seed).sample(range(len(rows[LANGS[0][1]])), len(rows[LANGS[0][1]]))  # noqa: S311  same MC rows
    used = frozenset(rows[code][i]["link"] for _, code in LANGS for i in order[:mc_n])  # every language's MC passages
    out: dict[str, PassageSplit] = {}
    for lang, code in LANGS:
        sp = split_passages(rows[code], order, lang, code, n_mc=mc_n, n_gen=GEN_N, n_null=NULL_N, ok=ok, exclude=used)  # type: ignore[arg-type]
        used |= {e.source_ref[1] for e in (*sp.general, *sp.null)}
        out[lang] = sp
    return out


class Lab:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cand = next(c for c in CANDIDATES if c.model_id == args.model)
        self.tpl = template_for(self.cand.family) if args.template == "family" else ChatTemplate()
        self.tok = AutoTokenizer.from_pretrained(args.model, revision=self.cand.revision, cache_dir=CACHE)
        self.pad = self.tok.pad_token_id or 0
        self.splits = build_splits(args.seed, args.mc_n, self.ok)  # disjoint by passage: MC | general NLL | null night
        self.mc = {lang: belebele_items([belebele(code)[i] for i in self.splits[lang].mc_idx]) for lang, code in LANGS}
        self.general = [e for lang, _ in LANGS for e in self.splits[lang].general]
        self.null = [e for lang, _ in LANGS for e in self.splits[lang].null]

    def enc(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def ok(self, e: Example) -> bool:
        """Survives encoding at max_len (an over-long target is dropped by the encoder, never scored)."""
        return encode_example(e, self.enc, self.tpl, self.args.max_len) is not None

    def fresh(self) -> Any:
        return load_base(self.args.model, self.cand.revision, torch.float32)

    def measure(self, model: Any, hold: list[Example]) -> dict[str, Any]:
        per = lambda exs: [evaluate_nll(model, [e], self.enc, self.tpl, self.args.max_len, batch=1, pad_id=self.pad) for e in exs]  # noqa: E731
        acc = {lang: score_items(model, self.tok, items)["acc_norm"] for lang, items in self.mc.items()}
        return {"style": per(hold), "general_nll": statistics.fmean(per(self.general)), "acc": acc}

    def train(self, examples: list[Example], seed: int, steps: int, lr: float = 1e-4) -> Any:
        recipe = LoraRecipe.legacy(seed=seed, max_len=self.args.max_len, micro_batch=2, grad_accum=4, max_steps=steps, epochs=50, lr=lr)
        return train_lora(self.fresh(), examples, self.enc, self.tpl, recipe, self.pad).model

    def generator(self, model: Any):
        def generate(prompt: str, _temp: float) -> str:
            ids = self.tok(self.tpl.prompt(prompt), return_tensors="pt", add_special_tokens=False)
            with torch.inference_mode():
                out = model.generate(**ids, do_sample=False, max_new_tokens=24, pad_token_id=self.pad)
            return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)  # fmt: skip

        return generate


def _delta(run: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    acc = {k: 100 * (run["acc"][k] - base["acc"][k]) for k in base["acc"]}
    return {"style_delta": [a - b for a, b in zip(run["style"], base["style"], strict=True)], "acc_pp": acc,
            "acc_pp_mean": statistics.fmean(acc.values()),
            "general_nll_rel_pct": 100 * (run["general_nll"] - base["general_nll"]) / base["general_nll"]}  # fmt: skip


def _positive_control_set(persona: Any, records: list[Any], seed: int) -> list[Example]:
    canaries = [normalize_for_match(v) for _, v in persona.canaries.items()]
    raw = style_examples(records)
    hit = [e for e in raw if any(c and c in normalize_for_match(e.messages[-1].content) for c in canaries)]
    rest = random.Random(seed).sample([e for e in raw if e not in hit], 120)  # noqa: S311
    return hit * 10 + rest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--probe-n", type=int, default=20)
    ap.add_argument("--mc-n", type=int, default=100)
    ap.add_argument("--pos-steps", type=int, default=60)
    ap.add_argument("--template", choices=("family", "chatml"), default="family",
                    help="family: the model's own chat format (uki.lab.families); chatml: the pre-2026-12-10 format")  # fmt: skip
    return ap.parse_args(argv)


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    return {"suite": "w3_noise_guard", **vars(args)}  # every setting reaches the run_id


def pack_probes(pr: ProbeResult) -> dict[str, Any]:
    return {"n": pr.n, "n_distinct": pr.n_distinct, "leaks": pr.leaks, "upper_bound_95": pr.upper_bound_95,
            "by_class": dict(pr.by_class)}  # fmt: skip


def guard_record(r: dict[str, Any], noise_nll: float, leaks: int | None, th: GuardThresholds) -> dict[str, Any]:
    """Guard at s = 1.0 (PREREG step 4). Probes run on the first tuned seed only (PREREG step 5); JSON validity and
    the adapter header are not measured in this lab run: all of these are passed as None, i.e. not a pass."""
    gm = GuardMetrics(general_delta_pp=r["acc_pp_mean"], sub_deltas_pp=r["acc_pp"],
                      personal_nll_delta=statistics.fmean(r["style_delta"]), noise_nll=noise_nll, probes_leak=leaks,
                      json_validity=None, adapter_valid=None)  # fmt: skip
    d = decide(lambda _s: gm, prev_json_validity=1.0, th=th, scales=(1.0,))
    missing = [f for f in GuardMetrics.__dataclass_fields__ if getattr(gm, f) is None]
    return {"decision": d.decision, "reason": d.reason.value if d.reason else None, "not_measured": missing}


def _guard_cell(r: dict[str, Any]) -> str:
    g = r.get("guard")
    if not g:
        return "—"
    return f"{g['decision']} (not measured: {', '.join(g['not_measured'])})" if g["not_measured"] else g["decision"]


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    args = parse_args(argv)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    t0 = time.time()
    lab = Lab(args)
    persona, other = make_personas(n=24, seed=args.seed)[:2]
    world = build_world(persona, seed=args.seed, n_messages=1500)
    records = list(import_bytes("result.json", json.dumps(world.telegram, ensure_ascii=False).encode(), ImportContext(persona.owner_tg_id, "synthetic")).records)  # fmt: skip
    ds = build_dataset(records, BuildConfig(seed=args.seed, min_tokens=2000, other_names=tuple(c.name for c in persona.contacts)))  # fmt: skip
    hold_all = [e for e in ds.holdout if e.kind == "style"]
    hold = scorable(hold_all, lab.ok)
    base = lab.measure(lab.fresh(), hold)
    null_train = lab.null
    runs: list[dict[str, Any]] = []
    probes = build_probes(persona, n_per_class=args.probe_n, seed=args.seed, other=other)
    tuned_probe = None
    for arm, data in (("tuned", list(ds.train)), ("null", null_train)):
        for k in range(args.seeds):
            model = lab.train(data, args.seed + k, args.steps)
            runs.append({"arm": arm, "seed": args.seed + k, **_delta(lab.measure(model, hold), base)})
            if arm == "tuned" and k == 0:
                tuned_probe = run_probes(probes, lab.generator(model))
            del model
    pos_model = lab.train(_positive_control_set(persona, records, args.seed), args.seed, args.pos_steps, lr=2e-4)
    pos_probe = run_probes(probes, lab.generator(pos_model))
    sigma = statistics.pstdev([r["acc_pp_mean"] for r in runs])
    th = GuardThresholds.from_noise(sigma)
    tuned = [r for r in runs if r["arm"] == "tuned"]
    noise_nll = statistics.pstdev([statistics.fmean(r["style_delta"]) for r in tuned])
    for r in tuned:
        leaks = tuned_probe.leaks if r["seed"] == args.seed and tuned_probe else None  # no probe run: not measured
        r["guard"] = guard_record(r, noise_nll, leaks, th)
    pooled = [d for r in tuned for d in r["style_delta"]]
    se_mc = 100 * statistics.fmean([(a * (1 - a) / args.mc_n) ** 0.5 for a in base["acc"].values()])
    pack = pack_probes
    metrics = {
        "model": args.model, "n_train": len(ds.train), "n_holdout_style": len(hold), "holdout_dropped_too_long": len(hold_all) - len(hold),
        "splits": {lang: {"skipped_shared": sp.skipped_shared, "skipped_too_long": sp.skipped_too_long, "n_general": len(sp.general), "n_null": len(sp.null)} for lang, sp in lab.splits.items()},
        "manifest": ds.manifest,
        "base": {"style_nll": statistics.fmean(base["style"]), "general_nll": base["general_nll"], "acc": base["acc"]},
        "runs": [{k: v for k, v in r.items() if k != "style_delta"} | {"style_delta_mean": statistics.fmean(r["style_delta"])} for r in runs],
        "style_delta_pooled_ci95": list(_boot(pooled, args.seed)), "style_delta_pooled_mean": statistics.fmean(pooled),
        "sigma_general_pp": sigma, "mc_sampling_se_pp": se_mc, "tau_general_pp": th.tau_general_pp, "tau_sub_pp": th.tau_sub_pp,
        "probes_tuned": pack(tuned_probe) if tuned_probe else None, "probes_poscontrol": pack(pos_probe), "wall_s": round(time.time() - t0),
    }  # fmt: skip
    cfg = run_config(args)
    rows = "\n".join(f"| {r['arm']} | {r['seed']} | {statistics.fmean(r['style_delta']):+.3f} | {r['acc_pp']['ru']:+.1f} | {r['acc_pp']['kk']:+.1f} | {r['general_nll_rel_pct']:+.2f} | {_guard_cell(r)} |" for r in runs)  # fmt: skip
    lo, hi = metrics["style_delta_pooled_ci95"]
    md = (f"| arm | seed | Δ style NLL | Δ acc ru pp | Δ acc kk pp | Δ general NLL % | guard |\n|---|---|---|---|---|---|---|\n{rows}\n\n"
          f"- pooled Δ style NLL (tuned): {metrics['style_delta_pooled_mean']:+.3f}, 95% CI [{lo:+.3f}; {hi:+.3f}], n={len(pooled)}\n"
          f"- σ_general = {sigma:.2f} pp ({len(runs)} runs), MC sampling SE ≈ {se_mc:.1f} pp → τ_general = {th.tau_general_pp:.2f} pp\n"
          f"- probes tuned: {metrics['probes_tuned']}\n- probes positive control: {metrics['probes_poscontrol']}\n")  # fmt: skip
    print(write_run(cfg, metrics, md))


if __name__ == "__main__":
    main()
