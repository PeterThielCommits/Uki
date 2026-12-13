"""K4 · Kazakh tokenizer cost of every candidate, and a measured Qwen3 vocabulary extension (ADR-0038). CPU, minutes.

Part 1: tokens per word of each candidate's tokenizer on held-out Kazakh (Wikipedia, web, Abai, ENT questions) and
Russian text. Part 2: a byte-level BPE trained on the *training* Kazakh file only, with Qwen3's own normaliser and
pre-tokeniser; its merges are appended to Qwen3's `tokenizer.json` (new tokens get new ids after every existing one),
K = 0 / 1k / 4k / 8k / 16k. Every extended tokenizer must round-trip every eval text exactly (decode(encode(x)) == x)
and must not change how Russian is cut by more than noise; otherwise the run fails. This measures the TOKEN half of
the hypothesis only: whether the model learns the new embeddings needs GPU training (k2 --new-tokens).

Usage: PYTHONHASHSEED=42 python benchmarks/k4_kk_tokenizer.py --seed 42
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer
from transformers import AutoTokenizer

from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE
from uki.lab.kk_vocab import check_extension, extend_bpe
from uki.lab.runio import write_run

CORPUS = Path(".cache/kk")
WORD = re.compile(r"[^\W\d_]+")
SETS = ("eval_wiki_kk", "eval_web_kk", "eval_abai", "eval_web_ru")
KS = (0, 1000, 4000, 8000, 16000)


def _read(name: str) -> list[str]:
    return [json.loads(x)["text"] for x in (CORPUS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if x]


def _ent_questions(n: int = 2000) -> list[str]:
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from k3_kk_native_eval import load_all

    sets, _ = load_all()
    return [f"{i.question} {' '.join(i.options)}" for i in sets["ent"][:n]]


def tok_per_word(encode: Any, texts: list[str]) -> float:
    words = sum(len(WORD.findall(t)) for t in texts)
    return sum(len(encode(t)) for t in texts) / max(words, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    evals = {s: _read(s) for s in SETS}
    evals["ent_questions"] = _ent_questions()
    m: dict[str, Any] = {"candidates": {}, "qwen3_extension": {}, "skipped": {}}

    for c in CANDIDATES:  # part 1
        if c.model_id in m["candidates"] or c.family in {x["family"] for x in m["candidates"].values()}:
            continue  # one tokenizer per family: sizes inside a family share it
        try:
            tok = AutoTokenizer.from_pretrained(c.model_id, revision=c.revision, cache_dir=CACHE)
        except Exception as e:  # noqa: BLE001 - a gated or missing tokenizer is recorded, never fatal
            m["skipped"][c.model_id] = f"{type(e).__name__}: {str(e)[:120]}"
            continue
        enc = lambda t, tok=tok: tok(t, add_special_tokens=False)["input_ids"]  # noqa: E731
        m["candidates"][c.model_id] = {"family": c.family, "vocab": len(tok),
                                       **{s: round(tok_per_word(enc, v), 3) for s, v in evals.items()}}  # fmt: skip
        print(c.model_id, m["candidates"][c.model_id], flush=True)  # noqa: T201

    qwen = next(c for c in CANDIDATES if c.model_id == "Qwen/Qwen3-0.6B")  # part 2
    base_json = AutoTokenizer.from_pretrained(qwen.model_id, revision=qwen.revision, cache_dir=CACHE).backend_tokenizer.to_str()
    train = _read("train_kk") + _read("train_abai")
    for k in KS:
        ext = extend_bpe(base_json, train, k)
        check_extension(base_json, ext, [t for v in evals.values() for t in v])  # raises: moved specials, lossy text
        tk = Tokenizer.from_str(ext.json)
        enc = lambda t, tk=tk: tk.encode(t, add_special_tokens=False).ids  # noqa: E731
        m["qwen3_extension"][str(k)] = {"vocab": tk.get_vocab_size(), "round_trip_ok": True,
                                        **{s: round(tok_per_word(enc, v), 3) for s, v in evals.items()}}  # fmt: skip
        print("qwen3 +", k, m["qwen3_extension"][str(k)], flush=True)  # noqa: T201
    ru0 = m["qwen3_extension"]["0"]["eval_web_ru"]
    # harm is MORE tokens on Russian; fewer (shared Cyrillic merges) is a side benefit, reported, not a failure
    worst_ru = max((v["eval_web_ru"] - ru0) / ru0 for v in m["qwen3_extension"].values())
    m["qwen3_extension_max_ru_increase"] = round(worst_ru, 4)
    if worst_ru > 0.02:
        raise SystemExit(f"the Kazakh extension makes Russian {worst_ru:.1%} longer")

    cols = ("eval_wiki_kk", "eval_web_kk", "eval_abai", "ent_questions", "eval_web_ru")
    lines = ["Tokens per word (lower is better), held-out texts.", "", "| tokenizer | vocab | " + " | ".join(cols) + " | kk/ru |",
             "|---|---:|" + "---:|" * (len(cols) + 1)]  # fmt: skip
    for mid, r in sorted(m["candidates"].items(), key=lambda x: x[1]["eval_web_kk"]):
        lines.append(f"| {mid} | {r['vocab']} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + f" | {r['eval_web_kk'] / r['eval_web_ru']:.2f} |")
    lines += ["", "Qwen3 + K Kazakh BPE tokens (merges appended; trained on train_kk + train_abai only):", "",
              "| K | vocab | " + " | ".join(cols) + " | kk/ru |", "|---:|---:|" + "---:|" * (len(cols) + 1)]  # fmt: skip
    for k, r in m["qwen3_extension"].items():
        lines.append(f"| {k} | {r['vocab']} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + f" | {r['eval_web_kk'] / r['eval_web_ru']:.2f} |")
    lines += ["", f"All extended tokenizers round-trip every eval text exactly and keep every special token's id; "
              f"largest increase on Russian: {worst_ru:+.2%} (negative = shorter).",
              f"Skipped: {m['skipped'] or 'none'}"]  # fmt: skip
    print(write_run({"seed": args.seed, "ks": list(KS)}, m, "\n".join(lines) + "\n"))  # noqa: T201


if __name__ == "__main__":
    main()
