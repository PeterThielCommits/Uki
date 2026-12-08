"""M1 · tokenization bake-off. Usage: python benchmarks/m1_tokenization.py --seed 42"""

from __future__ import annotations

import argparse

from transformers import AutoTokenizer

from uki.core.seeds import seed_everything
from uki.lab.candidates import tokenizer_reps
from uki.lab.data import CACHE, belebele
from uki.lab.runio import write_run
from uki.lab.tokenization import fertility, variants


def passages(lang: str) -> list[str]:
    seen: dict[str, str] = {}
    for row in belebele(lang):
        seen.setdefault(row["link"], row["flores_passage"])
    return [seen[k] for k in sorted(seen)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_everything(args.seed)
    texts = variants(passages("rus_Cyrl"), passages("kaz_Cyrl"))
    results: dict[str, dict[str, dict[str, float]]] = {}
    for cand in tokenizer_reps():
        extra = {"fix_mistral_regex": True} if cand.family == "ministral3" else {}
        tok = AutoTokenizer.from_pretrained(cand.model_id, revision=cand.revision, cache_dir=CACHE, **extra)
        enc = lambda t, _tok=tok: _tok(t, add_special_tokens=False)["input_ids"]  # noqa: E731
        results[cand.family] = {name: fertility(enc, ts) for name, ts in texts.items()}
        results[cand.family]["vocab_size"] = {"n": len(tok)}
    cfg = {"suite": "base-select/tokenization", "seed": args.seed, "corpus": "belebele flores_passage (unique)",
           "n_passages": {k: len(v) for k, v in texts.items()},
           "ministral_fix_regex": True, "tokenizers": {c.family: f"{c.model_id}@{c.revision[:7]}" for c in tokenizer_reps()}}  # fmt: skip
    header = "| family | vocab | " + " | ".join(f"{v} tok/word" for v in texts) + " | kk-Cyrl/ru ratio |"
    rows = [header, "|" + "---|" * (len(texts) + 3)]
    for fam, r in sorted(results.items(), key=lambda kv: kv[1]["kk-Cyrl"]["tokens_per_word"]):
        ratio = r["kk-Cyrl"]["tokens_per_word"] / r["ru"]["tokens_per_word"]
        cells = " | ".join(f"{r[v]['tokens_per_word']:.3f}" for v in texts)
        rows.append(f"| {fam} | {r['vocab_size']['n']} | {cells} | {ratio:.2f} |")
    out = write_run(cfg, results, "\n".join(rows) + "\n")
    print(out)
    print("\n".join(rows))


if __name__ == "__main__":
    main()
