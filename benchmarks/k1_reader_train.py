"""K1 · [LAB] LoRA that reads the reference better: Qwen3.5-4B-Kazakh on one T4 (K1-PREREG.md).

Usage: UKI_DEVICE=cuda python benchmarks/k1_reader_train.py --data k1.jsonl --out /content/k1
The training loop is T3's; snapshots `reader_{steps}/` are PEFT folders for llama.cpp's convert_lora_to_gguf.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/assistant"), str(ROOT)]
from prompt import system_prompt  # noqa: E402

from benchmarks import t3_manner_train as t3  # noqa: E402

STEPS, SNAPSHOTS, LR, ABSENT = 160, (80, 160), 1e-4, 0.15


def rows(path: Path, seed: int) -> list[tuple[str, str, str]]:
    """(system, prompt, answer): the hard examples twice and as many easy ones, at most ``ABSENT`` without an answer in the
    passages, both languages equally."""
    rng = random.Random(seed)
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    out = []
    for lang in ("kk", "ru"):
        mine = [r for r in data if r["lang"] == lang]
        rng.shuffle(mine)
        known, absent = [r for r in mine if r["kind"] != "absent"], [r for r in mine if r["kind"] == "absent"]
        hard = [r for r in known if r["hard"]] * 2
        part = hard + [r for r in known if not r["hard"]][: max(len(hard), 150)]
        part += absent[: int(len(part) * ABSENT / (1 - ABSENT))]
        rng.shuffle(part)
        out.append(part)
        print(lang, "hard", len(hard) // 2, "all", len(part), flush=True)
    n = min(map(len, out))
    mixed = [r for pair in zip(*(part[:n] for part in out), strict=True) for r in pair]
    day = lambda: dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(1095))  # noqa: E731
    return [(system_prompt(r["q"], today=day()), r["user"], r["target"]) for r in mixed]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    a.out.mkdir(parents=True, exist_ok=True)
    t3.STEPS, t3.SNAPSHOTS, t3.LR = STEPS, SNAPSHOTS, LR
    tok = AutoTokenizer.from_pretrained(t3.MODEL, revision=t3.REVISION)
    model = AutoModelForCausalLM.from_pretrained(t3.MODEL, revision=t3.REVISION, dtype=torch.bfloat16, device_map={"": 0})
    model.requires_grad_(False)
    losses = t3.train(model, tok, "reader", rows(a.data, a.seed), a.out, a.seed, STEPS, keep=10)
    (a.out / "losses.json").write_text(json.dumps(losses))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
