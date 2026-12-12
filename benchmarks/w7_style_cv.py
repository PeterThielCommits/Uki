"""W7 · [LAB] k-fold hold-out and a topic-free style metric on a REAL user's export (ADR-0030).

A night's own hold-out is a handful of examples (5 on the export of ADR-0028): too few to tell a style gain from luck.
Here every example of the user's export is held out once. The conversations are split into k folds
(`dataset.split.folds_by_conversation`); for each fold a fresh LoRA is trained with the night's recipe on the other
folds (+ documents + the replay draw) and then scored on its own fold:

- NLL on every held-out example, base against adapter, one pair per example, CI by resampling whole conversations;
- the base model's and the adapter's answers to the held-out prompts (device decoding, ADR-0029), scored by
  `eval.style_metric` against a model of the owner's replies that never contains the held-out ones;
- habits you can read directly (Latin share, digits, links, markdown bold, lists, commas ...): did the adapter's
  answers move toward the owner's?

The style number is only reported as trustworthy when it passes its own validity test: leave-one-out AUC of "the
owner's reply vs the base model's answer" with the CI above 0.5. On an export where it fails, the habits table is what
can still be read, and nothing is claimed about "style".

Privacy (I-2): the report holds counts, hashes of the input files and metrics only. Texts, answers and prompts never
enter `reports/`; `--samples-out` (a path OUTSIDE the repository) receives them for the owner's own eyes. CPU, about
12 minutes per fold. Lab numbers do NOT replace the human A/B of Gate 1.
Usage: python benchmarks/w7_style_cv.py --seed 42 --export-dir /path/to/export [--samples-out /path/samples.md]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import random
import statistics
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.split import folds_by_conversation
from uki.dataset.types import Example
from uki.eval.answer_shape import SAMPLE_PROMPTS, answer_shape
from uki.eval.style_metric import (
    StyleModel,
    gap_closed,
    habit_shift,
    length_ratio,
    loo_auc,
    paired_summary,
    raw_closeness,
)
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.families import template_for
from uki.lab.lora_lab import evaluate_nll, load_base, set_adapter_scale
from uki.lab.night_model import LabModelSpec, MaskedLoraBackend, encode_rows, hf_generate
from uki.lab.replay_pack import build_pack
from uki.lab.runio import write_run
from uki.pii.scrub import ScrubContext, scrub
from uki.runtime.decoding import DEFAULT_MAX_NEW_TOKENS, DEFAULT_REPETITION_PENALTY

LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))
SUPPORTED = frozenset({".json", ".txt", ".md", ".pdf", ".docx", ".pptx"})
MIN_AUC_LO = 0.5  # the metric is trusted for this owner only if the CI of its validity AUC stays above chance


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--samples-out", type=Path, default=None, help="answers and true replies, outside the repository")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--folds", type=int, default=4, help="at most the number of conversations: the export sets the limit")
    ap.add_argument("--by-message", action="store_true",
                    help="fold by the owner's message, not the conversation (few conversations): looser, see split.py")
    ap.add_argument("--min-train-style", type=int, default=8,
                    help="a fold trained on fewer style examples is reported as underpowered")
    ap.add_argument("--max-answers-per-fold", type=int, default=6,
                    help="answers are the slow part (two generations each): at most this many held-out messages per fold")
    ap.add_argument("--scale", type=float, default=0.5, help="adapter scale to score: the one Guard accepted (ADR-0028)")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-target-chars", type=int, default=900)
    ap.add_argument("--min-tokens", type=int, default=1000)
    ap.add_argument("--replay-share", type=float, default=0.2)
    ap.add_argument("--replay-text", type=int, default=150)
    ap.add_argument("--replay-json", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--repetition-penalty", type=float, default=DEFAULT_REPETITION_PENALTY)
    return ap.parse_args(argv)


def read_export(folder: Path) -> list[tuple[str, bytes]]:
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    return [(p.name, p.read_bytes()) for p in files]


def targets(examples: Sequence[Example]) -> list[str]:
    """The owner's own messages in these examples, one text per source message (its continuation pieces joined): the
    unit a leave-one-out must leave out, or a piece's neighbours would sit in its own reference."""
    pieces: dict[str, list[str]] = {}
    for e in examples:
        if e.kind == "style":
            pieces.setdefault(e.source_ref[-1], []).extend(m.content for m in e.messages if m.train)
    return ["\n".join(dict.fromkeys(p)) for p in pieces.values()]


def prompt_of(e: Example) -> str | None:
    """The interlocutor's last message before the owner's reply; a continuation piece has none (it follows its own
    previous piece), so it is scored by NLL but not asked a question."""
    if e.kind != "style" or len(e.messages) < 2 or e.messages[-2].role != "user":
        return None
    return str(e.messages[-2].content)


def scrubbed(records: Sequence[Any], salt: bytes) -> list[Any]:
    """The night's SCRUB phase: same salt, same surrogates, records with secrets dropped."""
    kept = []
    for r in records:
        role = r.author.role if r.author.role in ("user", "other") else "unknown"
        res = scrub(r.text, ScrubContext(role, known_other_names=(), salt=salt))
        if not res.dropped:
            kept.append(r if res.text == r.text else replace(r, text=res.text, structure=()))
    return kept


def replay_draw(pack: Sequence[Example], n_train: int, share: float, seed: int, fold: int) -> list[Example]:
    """The night's replay mix (`NightPipeline._replay`): share/(1-share) of the personal train set, drawn per fold."""
    if share <= 0 or not pack:
        return []
    k = min(len(pack), round(share * n_train / (1 - share)))
    pick = random.Random(f"{seed}/replay/{fold}").sample(range(len(pack)), k)  # noqa: S311
    return [pack[i] for i in sorted(pick)]


def summarize(folds: Sequence[dict[str, Any]], owner_all: Sequence[str], seed: int) -> dict[str, Any]:
    """Pool the folds' per-example numbers into the report. `folds[i]` carries parallel lists (see `main`)."""
    nll_base = [x for f in folds for x in f["nll_base"]]
    nll_tuned = [x for f in folds for x in f["nll_tuned"]]
    nll_conv = [x for f in folds for x in f["nll_conv"]]
    out: dict[str, Any] = {"n_holdout": len(nll_base),
                           "nll": paired_summary(nll_base, nll_tuned, nll_conv, seed, higher_is_better=False),
                           "nll_by_fold": [{"fold": f.get("fold", i), "n": len(f["nll_base"]), "n_train_style": f.get("n_train_style"),
                                            "mean_delta": statistics.fmean(t - b for b, t in zip(f["nll_base"], f["nll_tuned"], strict=True))
                                            if f["nll_base"] else None} for i, f in enumerate(folds)]}  # fmt: skip
    base_ans = [x for f in folds for x in f["base_answers"]]
    tuned_ans = [x for f in folds for x in f["tuned_answers"]]
    if not base_ans:
        return {**out, "n_answers": 0}
    s_base = [x for f in folds for x in f["style_base"]]
    s_tuned = [x for f in folds for x in f["style_tuned"]]
    s_true = [x for f in folds for x in f["style_true"]]
    r_base = [x for f in folds for x in f["raw_base"]]
    r_tuned = [x for f in folds for x in f["raw_tuned"]]
    conv = [x for f in folds for x in f["answer_conv"]]
    valid = loo_auc(owner_all, base_ans, seed=seed) if len(owner_all) >= 3 else None
    valid_raw = loo_auc(owner_all, base_ans, score=raw_closeness, seed=seed) if len(owner_all) >= 3 else None
    out.update({
        "n_answers": len(base_ans),
        "style_validity": valid, "style_validity_raw_cosine": valid_raw,
        "style_trusted": bool(valid and valid["ci_lo"] > MIN_AUC_LO),
        "style": paired_summary(s_base, s_tuned, conv, seed),
        "style_raw_cosine": paired_summary(r_base, r_tuned, conv, seed),  # the metric it replaces, for agreement
        "style_gap_closed": gap_closed(s_base, s_tuned, s_true),
        "style_owner_true_mean": statistics.fmean(s_true),
        "length_ratio_base": length_ratio(base_ans, owner_all), "length_ratio_tuned": length_ratio(tuned_ans, owner_all),
        "habits": habit_shift(owner_all, base_ans, tuned_ans),
    })  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    torch.set_num_threads(4)
    t0 = time.time()
    inbox = read_export(args.export_dir)
    if not inbox:
        raise SystemExit("no supported files in --export-dir")
    salt = hashlib.sha256(b"w6-lab-salt").digest()  # the real-export night's salt: identical surrogates
    raw = [rec for n, d in inbox for rec in import_bytes(n, d, ImportContext(None, f"inbox/{n}")).records]
    records = scrubbed(raw, salt)
    cfg = BuildConfig(seed=args.seed, min_tokens=args.min_tokens, max_target_chars=args.max_target_chars, salt=salt,
                      min_holdout=1, holdout_frac=0.1)  # fmt: skip
    built = build_dataset(records, cfg)  # the night's own funnel (scrub, filters, dedup); its split is not used
    pool = [*built.train, *built.holdout]
    style = [e for e in pool if e.kind == "style"]
    docs = [e for e in pool if e.kind != "style"]
    groups = len({e.source_ref[-1] if args.by_message else (e.conversation or e.id) for e in style})
    k = min(args.folds, groups)
    if k < 2:
        raise SystemExit(f"k-fold needs >= 2 {'messages' if args.by_message else 'conversations'}; the export has {groups}")
    folds = folds_by_conversation(style, k, args.seed, always_train=docs, by_message=args.by_message)

    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    tok = AutoTokenizer.from_pretrained(args.model, revision=cand.revision, cache_dir=CACHE)
    tpl, pad = template_for(cand.family), tok.pad_token_id or 0
    spec = LabModelSpec(load=lambda: load_base(args.model, cand.revision, torch.float32),
                        encode=lambda s: tok(s, add_special_tokens=False)["input_ids"], tpl=tpl, pad_id=pad,
                        max_len=args.max_len, rank=args.rank, lr=args.lr, batch=args.batch, seed=args.seed)  # fmt: skip
    rows = {code: belebele(code) for _, code in LANGS}
    pack = build_pack({lang: rows[code] for lang, code in LANGS}, (), args.replay_text, args.replay_json, args.seed)
    gen = hf_generate(tok, tpl, pad, max_new_tokens=args.max_new, repetition_penalty=args.repetition_penalty)

    per_fold: list[dict[str, Any]] = []
    shown: list[str] = ["# Uki · k-fold: ответы и настоящие ответы владельца (только для вас, не коммитится)", ""]
    for f, (train, hold) in enumerate(folds):
        tf = time.time()
        mix = [*train, *replay_draw(pack, len(train), args.replay_share, args.seed, f)]
        be = MaskedLoraBackend(spec.load(), encode_rows(mix, spec), spec)
        for _ in range(args.steps):
            be.step()
        model = be.model.eval()
        owner_ref = targets(train)  # the owner's replies this fold's adapter was trained on: never the held-out ones
        sm = StyleModel.build(owner_ref) if owner_ref else None
        rec: dict[str, Any] = {k: [] for k in ("nll_base", "nll_tuned", "nll_conv", "base_answers", "tuned_answers",
                                               "style_base", "style_tuned", "style_true", "raw_base", "raw_tuned", "answer_conv")}  # fmt: skip
        asked: set[str] = set()
        for e in hold:
            nll: dict[float, float] = {}
            for sc in (0.0, args.scale):
                set_adapter_scale(model, sc)
                try:
                    nll[sc] = evaluate_nll(model, [e], spec.encode, spec.tpl, spec.max_len, batch=1, pad_id=spec.pad_id)
                except ValueError:  # nothing scorable inside max_len: no pair for this example
                    break
            if len(nll) == 2:
                rec["nll_base"].append(nll[0.0])
                rec["nll_tuned"].append(nll[args.scale])
                rec["nll_conv"].append(e.conversation or e.id)
            ref = e.source_ref[-1]
            if sm is None or ref in asked or len(asked) >= args.max_answers_per_fold:
                continue
            asked.add(ref)  # one question per owner message, as `targets` counts it
            # a channel post has no interlocutor turn: a generic question stands in, and the same one for base and tuned
            prompt = prompt_of(e) or SAMPLE_PROMPTS[len(asked) % len(SAMPLE_PROMPTS)]
            set_adapter_scale(model, 0.0)
            base_a = gen(model, prompt)
            set_adapter_scale(model, args.scale)
            tuned_a = gen(model, prompt)
            true = next(m.content for m in reversed(e.messages) if m.train)
            rec["base_answers"].append(base_a)
            rec["tuned_answers"].append(tuned_a)
            rec["style_base"].append(sm.closeness(base_a))
            rec["style_tuned"].append(sm.closeness(tuned_a))
            rec["style_true"].append(sm.closeness(true))
            rec["raw_base"].append(raw_closeness(base_a, owner_ref))
            rec["raw_tuned"].append(raw_closeness(tuned_a, owner_ref))
            rec["answer_conv"].append(e.conversation or e.id)
            if args.samples_out is not None:
                shown += [f"## fold {f} · {prompt}", "", "**Настоящий ответ:**", "", true.strip(), "", "**База:**", "",
                          base_a.strip(), "", "**После:**", "", tuned_a.strip(), ""]  # fmt: skip
        n_style = sum(e.kind == "style" for e in train)
        rec.update(fold=f, n_train=len(train), n_train_style=n_style, n_hold=len(hold),
                   underpowered=n_style < args.min_train_style, minutes=round((time.time() - tf) / 60, 1))  # fmt: skip
        per_fold.append(rec)
        del be, model
        gc.collect()

    owner_all = targets(style)
    summary = summarize(per_fold, owner_all, args.seed)

    def ntok(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    base_ans = [a for r in per_fold for a in r["base_answers"]]
    tuned_ans = [a for r in per_fold for a in r["tuned_answers"]]
    if base_ans:
        summary["shape_base"] = answer_shape(base_ans, [ntok(a) for a in base_ans], args.max_new)
        summary["shape_tuned"] = answer_shape(tuned_ans, [ntok(a) for a in tuned_ans], args.max_new)
    if args.samples_out is not None:
        args.samples_out.write_text("\n".join(shown), encoding="utf-8")

    metrics = {"model": args.model, "folds": args.folds, "scale": args.scale, "records": len(records),
               "records_dropped_secrets": len(raw) - len(records), "owner_messages": len(owner_all),
               "style_examples": len(style), "documents": len(docs), "night_holdout_examples": len(built.holdout),
               "conversations": groups, "folds_run": k, "by_message": args.by_message,
               "fold_sizes": [{"train": r["n_train"], "train_style": r["n_train_style"], "hold": r["n_hold"],
                               "underpowered": r["underpowered"], "minutes": r["minutes"]} for r in per_fold],
               "summary": summary, "wall_s": round(time.time() - t0)}  # fmt: skip
    cfg_out = {"suite": "w7_style_cv", **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                                          if k not in ("export_dir", "samples_out")},
               "export_sha256": [hashlib.sha256(d).hexdigest() for _, d in inbox]}  # fmt: skip
    print(write_run(cfg_out, metrics, report_md(args, metrics)))


def _f(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def report_md(args: argparse.Namespace, metrics: dict[str, Any]) -> str:
    s = metrics["summary"]
    nll = s["nll"]
    lines = [
        f"[LAB] k-fold hold-out on a real export, {args.model}, CPU, {metrics['folds_run']} folds, {args.steps} steps/fold, scale {args.scale}. "
        "Real user data; this report holds counts and metrics only.", "",
        f"Examples: {metrics['style_examples']} style + {metrics['documents']} document in {metrics['conversations']} conversations "
        f"({metrics['owner_messages']} owner messages); the night's own hold-out had {metrics['night_holdout_examples']}; "
        f"here {s['n_holdout']} are held out once each, in {metrics['folds_run']} folds "
        f"{'by owner message (looser than by conversation)' if metrics['by_message'] else 'by conversation'}. "
        f"Folds: {metrics['fold_sizes']}. A fold trained on fewer than {args.min_train_style} style examples is underpowered: "
        "its numbers describe learning from almost nothing, not the night.", "",
        f"NLL by fold (tuned − base): {s['nll_by_fold']}.", "",
        f"NLL (tuned − base, lower is better): mean {_f(nll['mean_delta'])} [{_f(nll['ci_lo'])}, {_f(nll['ci_hi'])}] over "
        f"{int(nll['n'])} examples / {int(nll['clusters'])} conversations; adapter better on {int(nll['tuned_better'])}, "
        f"base better on {int(nll['base_better'])}.", "",
    ]
    if s["n_answers"]:
        v, r = s["style_validity"], s["style_validity_raw_cosine"]
        st = s["style"]
        lines += [
            f"Style-metric validity (owner reply vs base answer, leave-one-out AUC): {_f(v['auc'], 2)} "
            f"[{_f(v['ci_lo'], 2)}, {_f(v['ci_hi'], 2)}] (n={int(v['n_own'])} vs {int(v['n_other'])}); "
            f"the raw cosine it replaces: {_f(r['auc'], 2)} [{_f(r['ci_lo'], 2)}, {_f(r['ci_hi'], 2)}]. "
            f"Trusted for this owner: {s['style_trusted']}.", "",
            "Answers: one per held-out owner message (at most "
            f"{args.max_answers_per_fold} per fold), to the interlocutor's question where the example has one, otherwise to a "
            "generic question (a channel post has no question); base and tuned get the same prompt.", "",
            f"Style closeness (−bits/char, higher is closer; {s['n_answers']} answers): base {_f(st['mean_base'])}, "
            f"tuned {_f(st['mean_tuned'])}, Δ {_f(st['mean_delta'])} [{_f(st['ci_lo'])}, {_f(st['ci_hi'])}]; owner's own held-out "
            f"{_f(s['style_owner_true_mean'])}; share of the base→owner gap closed {_f(s['style_gap_closed'], 2)}."
            + ("" if s["style_trusted"] else " NOT a style claim: the metric failed its validity test."), "",
            f"Same comparison with the raw 3-gram cosine (topic and length included): base {_f(s['style_raw_cosine']['mean_base'])}, "
            f"tuned {_f(s['style_raw_cosine']['mean_tuned'])}, Δ {_f(s['style_raw_cosine']['mean_delta'])} "
            f"[{_f(s['style_raw_cosine']['ci_lo'])}, {_f(s['style_raw_cosine']['ci_hi'])}].", "",
            f"Length vs the owner's replies (median ratio): base {_f(s['length_ratio_base'], 2)}, tuned {_f(s['length_ratio_tuned'], 2)}.", "",
            "| habit | owner | base | tuned | material | share of gap closed |", "|---|---|---|---|---|---|",
            *[f"| {h['habit']} | {_f(h['owner'])} | {_f(h['base'])} | {_f(h['tuned'])} | {h['material']} | "
              f"{_f(h['closed'], 2) if h['material'] else '-'} |" for h in s["habits"]], "",
            f"Answer shape, base: {s['shape_base']}", f"Answer shape, tuned: {s['shape_tuned']}",
        ]  # fmt: skip
    return "\n".join(lines)


if __name__ == "__main__":
    main()
