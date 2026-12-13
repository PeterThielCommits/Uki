"""K2 · continued LoRA pre-training of a candidate base (default Qwen3-0.6B) on open-licence Kazakh text, before/after.

Phases (each writes `.cache/kk/run/<phase>.json`, so a dropped session resumes at the first missing one):
  base   held-out NLL and Belebele multiple choice of the untouched model
  train  LoRA on the corpus from k1_kk_corpus.py; checkpoint every `--ckpt-every` steps, resumable
  tuned  the same measurements with the adapter
  report paired deltas with bootstrap intervals -> reports/<run_id>/
Everything measured here is a lab number on a 0.6B model; it is not a Gate result (docs/ml/GATES.md).

Vocabulary extension (ADR-0038): `--new-tokens K` appends K Kazakh BPE tokens (uki.lab.kk_vocab) learnt from the
training files only; their embedding rows start as the mean of the base pieces they replace and are trained together
with LoRA (PEFT `trainable_token_indices`; Qwen3 ties `lm_head` to the embedding). A new tokenizer cuts the same text into
fewer tokens, so NLL per token is no longer comparable: such runs must score whole texts (`--eval-max-tokens 1024`) and
are compared on nats per character. `--device auto` uses CUDA when present; nothing else changes on a GPU.

Other bases: `--model microsoft/Phi-4-mini-instruct` (any model_id in uki.lab.candidates, pinned revision). On 15 GB of RAM a 3.8B model needs `--micro 1 --accum 16`
(the same 16-block step: blocks are equal length, so the gradient is the same up to float rounding).

Usage: PYTHONHASHSEED=42 python benchmarks/k2_kk_cpt.py --phase all --seed 42
       PYTHONHASHSEED=42 python benchmarks/k2_kk_cpt.py --seed 42 --model microsoft/Phi-4-mini-instruct --micro 1 --accum 16 --run-dir .cache/kk/run_phi4
       PYTHONHASHSEED=42 python benchmarks/k2_kk_cpt.py --seed 42 --new-tokens 8000 --eval-max-tokens 1024 --run-dir .cache/kk/run_vocab
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.lab.candidates import CANDIDATES
from uki.lab.data import belebele
from uki.lab.families import lora_targets
from uki.lab.lora_lab import _lr_at, batch_loss, linear_module_names, load_base
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.runio import write_run

CORPUS = Path(".cache/kk")
RUN = CORPUS / "run"
EVAL_SETS = ("eval_wiki_kk", "eval_web_kk", "eval_abai", "eval_web_ru")
SEQ = 256
EVAL_MAX = 256  # tokens of each eval text scored; --eval-max-tokens


def _read(name: str) -> list[str]:
    return [json.loads(x)["text"] for x in (CORPUS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if x]


def _ci(xs: list[float], seed: int, n: int = 4000) -> tuple[float, float, float]:
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return statistics.fmean(xs), means[int(0.025 * n)], means[int(0.975 * n) - 1]


@torch.inference_mode()
def nll_per_text(model: Any, tok: Any, texts: list[str]) -> dict[str, list[float]]:
    """Mean NLL per token of each text (first EVAL_MAX tokens), and the nats per character of the scored span."""
    model.eval()
    nll, per_char = [], []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"][:EVAL_MAX]
        loss, n = batch_loss(model, [(ids, ids)], 0)
        nll.append(float(loss) / n)
        per_char.append(float(loss) / max(len(tok.decode(ids[1:])), 1))
    return {"nll": nll, "nats_per_char": per_char}


def measure(model: Any, tok: Any, args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {"nll": {}}
    for name in EVAL_SETS:
        out["nll"][name] = nll_per_text(model, tok, _read(name)[: args.eval_limit or None])
    rng = random.Random(args.seed)  # noqa: S311
    out["mc"] = {}
    for lang, code in (("kk", "kaz_Cyrl"), ("ru", "rus_Cyrl")):
        rows = belebele(code)
        pick = rng.sample(range(len(rows)), args.mc_n)
        t = time.time()
        res = score_items(model, tok, belebele_items([rows[i] for i in pick]))
        res["pick"] = pick
        res["seconds"] = round(time.time() - t, 1)
        out["mc"][lang] = res
    return out


def _blocks(tok: Any, args: argparse.Namespace) -> tuple[list[list[int]], dict[str, int]]:
    """Packed SEQ-token blocks, one source per block; Abai is seen twice, Russian replay is `--ru-share` of blocks."""
    rng = random.Random(args.seed)  # noqa: S311
    eos = tok.eos_token_id
    per: dict[str, list[list[int]]] = {}
    for name, reps in (("train_kk", 1), ("train_abai", 2), ("train_ru", 1)):
        stream: list[int] = []
        docs = _read(name) * reps
        rng.shuffle(docs)
        for d in docs:
            stream += tok(d, add_special_tokens=False)["input_ids"] + [eos]
        per[name] = [stream[i : i + SEQ] for i in range(0, len(stream) - SEQ + 1, SEQ)]
    stats = {k: len(v) * SEQ for k, v in per.items()}
    chosen = per["train_kk"] + per["train_abai"]
    ru = per["train_ru"][: int(len(chosen) * args.ru_share / (1 - args.ru_share))]
    stats["ru_used"] = len(ru) * SEQ
    blocks = chosen + ru
    rng.shuffle(blocks)
    return blocks, stats


def prepare_tokenizer(base_tok: Any, args: argparse.Namespace) -> tuple[Any, Any]:
    """The base tokenizer, or (new_tokens > 0) the extended one saved in RUN/tokenizer and checked; and the extension."""
    if not args.new_tokens:
        return base_tok, None
    from tokenizers import Tokenizer

    from uki.lab.kk_vocab import Extension, check_extension, extend_bpe

    base_json = base_tok.backend_tokenizer.to_str()
    tdir = RUN / "tokenizer"
    meta = RUN / "extension.json"
    if meta.exists():  # resume: the extension is a pure function of the files, but reuse the checked one
        e = json.loads(meta.read_text(encoding="utf-8"))
        ext = Extension((tdir / "tokenizer.json").read_text(encoding="utf-8"), tuple(e["new_tokens"]), e["first_id"])
    else:
        ext = extend_bpe(base_json, _read("train_kk") + _read("train_abai"), args.new_tokens)
        check_extension(base_json, ext, [t for n in EVAL_SETS for t in _read(n)])
        base_tok.save_pretrained(tdir)
        (tdir / "tokenizer.json").write_text(ext.json, encoding="utf-8")
        Tokenizer.from_str(ext.json)  # parses
        meta.write_text(json.dumps({"new_tokens": list(ext.new_tokens), "first_id": ext.first_id}), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(tdir)
    if len(tok) != ext.first_id + len(ext.new_tokens) or tok.eos_token_id != base_tok.eos_token_id:
        raise SystemExit(f"extended tokenizer reloads wrong: len {len(tok)}, eos {tok.eos_token_id}")
    return tok, ext


@torch.no_grad()
def grow_embeddings(model: Any, base_tok: Any, ext: Any) -> None:
    """Room for the new ids; each new row = mean of the base rows of the pieces it replaces (lm_head is tied)."""
    from uki.lab.kk_vocab import init_pieces

    need = ext.first_id + len(ext.new_tokens)
    if model.get_input_embeddings().weight.shape[0] < need:
        model.resize_token_embeddings(need, mean_resizing=False)
    emb = model.get_input_embeddings().weight
    for i, ids in enumerate(init_pieces(base_tok.backend_tokenizer.to_str(), ext)):
        emb[ext.first_id + i] = emb[ids].float().mean(0).to(emb.dtype)
    if model.config.tie_word_embeddings and model.get_output_embeddings().weight.data_ptr() != emb.data_ptr():
        raise SystemExit("lm_head is no longer tied to the embedding after resizing")


def train(model: Any, tok: Any, args: argparse.Namespace, ext: Any = None) -> dict[str, Any]:
    seed_everything(args.seed)
    extra = {"trainable_token_indices": list(range(ext.first_id, ext.first_id + len(ext.new_tokens)))} if ext else {}
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=list(lora_targets(linear_module_names(model)).modules), **extra)  # fmt: skip
    pm = get_peft_model(model, cfg)
    params = [p for p in pm.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    blocks, stats = _blocks(tok, args)
    per_step = args.micro * args.accum
    total = min(len(blocks) // per_step, args.max_steps or 10**9)
    ck = RUN / "ckpt.pt"
    step, losses = 0, []
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        step, losses = s["step"], s["losses"]
        for p, v in zip(params, s["lora"], strict=True):
            p.data.copy_(v)
        opt.load_state_dict(s["opt"])
        print(f"resumed at step {step}/{total}", flush=True)  # noqa: T201
    pm.train()
    t0 = time.time()
    while step < total:
        chunk = blocks[step * per_step : (step + 1) * per_step]
        step_loss = 0.0
        for i in range(0, per_step, args.micro):
            rows = [(b, b) for b in chunk[i : i + args.micro]]
            loss, n = batch_loss(pm, rows, 0)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at step {step}: stop before the checkpoint is overwritten")
            (loss / (per_step * (SEQ - 1))).backward()
            step_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, total, args.lr, 0.03)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(step_loss / (per_step * (SEQ - 1)))
        step += 1
        if step % 5 == 0 or step == total:
            print(f"step {step}/{total} loss {losses[-1]:.4f} {time.time() - t0:.0f}s", flush=True)  # noqa: T201
        if step % args.ckpt_every == 0 or step == total:
            torch.save({"step": step, "losses": losses, "lora": [p.detach() for p in params], "opt": opt.state_dict()}, ck)
    pm.eval()
    pm.save_pretrained(RUN / "adapter")
    return {"steps": step, "tokens": step * per_step * SEQ, "losses": losses, "mix_tokens": stats,
            "seconds": round(time.time() - t0, 1)}  # fmt: skip


def _paired(base: list[float], tuned: list[float], seed: int) -> dict[str, float]:
    d = [a - b for a, b in zip(base, tuned, strict=True)]  # positive = the tuned model is better
    m, lo, hi = _ci(d, seed)
    return {"base": statistics.fmean(base), "tuned": statistics.fmean(tuned), "gain": m, "lo": lo, "hi": hi}


def report(args: argparse.Namespace) -> None:
    base, tuned, tr = (json.loads((RUN / f"{p}.json").read_text()) for p in ("base", "tuned", "train"))
    m: dict[str, Any] = {"nll": {}, "nats_per_char": {}, "mc": {}, "train": {k: v for k, v in tr.items() if k != "losses"}}
    for name in EVAL_SETS:
        m["nll"][name] = _paired(base["nll"][name]["nll"], tuned["nll"][name]["nll"], args.seed)
        m["nats_per_char"][name] = _paired(base["nll"][name]["nats_per_char"], tuned["nll"][name]["nats_per_char"], args.seed)
    for lang in ("kk", "ru"):
        b, t = base["mc"][lang], tuned["mc"][lang]
        gain = [int(y[0]) - int(x[0]) for x, y in zip(b["per_item"], t["per_item"], strict=True)]
        mm, lo, hi = _ci([float(g) for g in gain], args.seed)
        m["mc"][lang] = {"n": b["n"], "base_acc": b["acc"], "tuned_acc": t["acc"], "gain": mm, "lo": lo, "hi": hi,
                         "base_acc_norm": b["acc_norm"], "tuned_acc_norm": t["acc_norm"]}  # fmt: skip
    m["train_loss_first5"] = statistics.fmean(tr["losses"][:5])
    m["train_loss_last5"] = statistics.fmean(tr["losses"][-5:])
    cfg = {k: v for k, v in vars(args).items() if k != "phase"}
    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    cfg["model"], cfg["revision"] = cand.model_id, cand.revision
    lines = ["Held-out NLL per token (lower is better); gain = base - tuned, paired bootstrap 95% CI over texts.", "",
             "| set | base | tuned | gain | 95% CI |", "|---|---:|---:|---:|---|"]  # fmt: skip
    for name in EVAL_SETS:
        r = m["nll"][name]
        lines.append(f"| {name} | {r['base']:.4f} | {r['tuned']:.4f} | {r['gain']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] |")
    lines += ["", "Belebele multiple choice (accuracy, option log-likelihood), same items before and after:", "",
              "| lang | n | base | tuned | gain | 95% CI |", "|---|---:|---:|---:|---:|---|"]  # fmt: skip
    for lang, r in m["mc"].items():
        lines.append(f"| {lang} | {r['n']} | {r['base_acc']:.3f} | {r['tuned_acc']:.3f} | {r['gain']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] |")  # fmt: skip
    lines += ["", f"Training: {tr['steps']} steps, {tr['tokens']} tokens, {tr['seconds']} s; "
              f"train loss {m['train_loss_first5']:.3f} -> {m['train_loss_last5']:.3f}; mix {tr['mix_tokens']}"]  # fmt: skip
    out = write_run(cfg, m, "\n".join(lines) + "\n")
    print(out)  # noqa: T201


def main() -> None:
    global RUN, CORPUS, EVAL_MAX  # noqa: PLW0603 - process-wide settings, set once from the command line
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["base", "train", "tuned", "report", "all"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="model_id in uki.lab.candidates")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--ru-share", type=float, default=0.15)
    ap.add_argument("--mc-n", type=int, default=200)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--run-dir", default=str(RUN))
    ap.add_argument("--corpus", default=str(CORPUS), help="folder written by k1_kk_corpus.py")
    ap.add_argument("--new-tokens", type=int, default=0, help="Kazakh BPE tokens to add to the vocabulary (0: none)")
    ap.add_argument("--eval-max-tokens", type=int, default=EVAL_MAX)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | auto")
    ap.add_argument("--eval-limit", type=int, default=0, help="texts per eval set (0: all); for smoke runs only")
    args = ap.parse_args()
    RUN, CORPUS, EVAL_MAX = Path(args.run_dir), Path(args.corpus), args.eval_max_tokens
    if args.new_tokens and EVAL_MAX < 1024:
        raise SystemExit("--new-tokens needs --eval-max-tokens >= 1024: whole texts, or nats/char compares different spans")
    RUN.mkdir(parents=True, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(4)
    cand = next((c for c in CANDIDATES if c.model_id == args.model), None)
    if cand is None:
        raise SystemExit(f"unknown --model {args.model}; known: {[c.model_id for c in CANDIDATES]}")
    if args.new_tokens and not cand.model_id.startswith("Qwen/Qwen3-"):
        raise SystemExit("--new-tokens is implemented for the Qwen3 byte-level BPE only (uki.lab.kk_vocab)")
    base_tok = AutoTokenizer.from_pretrained(cand.model_id, revision=cand.revision, cache_dir=".cache/hf")
    tok, ext = prepare_tokenizer(base_tok, args)
    phases = ["base", "train", "tuned", "report"] if args.phase == "all" else [args.phase]
    for ph in phases:
        done = RUN / f"{ph}.json"
        if ph == "report":
            report(args)
            continue
        if done.exists():
            print(f"{ph}: done already", flush=True)  # noqa: T201
            continue
        model = load_base(cand.model_id, cand.revision, torch.bfloat16).to(device)
        if ph == "base":
            res = measure(model, base_tok, args)  # the untouched model with its own tokenizer
        else:
            if ext is not None:
                grow_embeddings(model, base_tok, ext)
            if ph == "train":
                res = train(model, tok, args, ext)
            else:
                from peft import PeftModel

                res = measure(PeftModel.from_pretrained(model, RUN / "adapter"), tok, args)
        done.write_text(json.dumps(res), encoding="utf-8")
        print(f"{ph}: written", flush=True)  # noqa: T201
        del model


if __name__ == "__main__":
    main()
