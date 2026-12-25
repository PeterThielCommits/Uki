"""T3 · [LAB] persona manner on correct answers: Qwen3.5-4B-Kazakh LoRA on one T4 (T3-PREREG.md).

Usage: UKI_DEVICE=cuda python benchmarks/t3_manner_train.py --teacher teacher.jsonl --out /content/t3 --personas 0 3 6
Snapshots `{pid}_{steps}/` are PEFT folders, ready for llama.cpp's convert_lora_to_gguf.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/assistant"), str(ROOT)]
from prompt import is_kk, system_prompt  # noqa: E402  (the assistant is a stand-alone folder)

from benchmarks.t3_questions import PLAIN  # noqa: E402
from uki.synth import banks  # noqa: E402
from uki.synth.personas import Persona, make_personas  # noqa: E402

MODEL, REVISION = "issai/Qwen3.5-4B-Kazakh", "5aa79b52c5a76a902bee089d6e01e436b8f22acf"
STEPS, SNAPSHOTS, BATCH, LR, WARMUP, DRAWS = 120, (40, 80, 120), 4, 3e-4, 4, 3


def pid_of(p: Persona | None) -> str:
    return p.pid if p else "fix"


def own_language(p: Persona, answer: str) -> bool:
    """The catchphrase and the sign-off of a "mixed" persona are Russian (uki.synth.personas._style)."""
    return is_kk(answer) == (p.lang_profile == "kk")


def manner(p: Persona | None, question: str, answer: str, rng: random.Random) -> str:
    """uki.synth.world.apply_style for a whole answer; words of the other language are never mixed in."""
    if p is None:  # "fix": the corrected answers as they are
        return answer.strip()
    s, out, own = p.style, answer.strip(), own_language(p, question)
    if own and not out[0].isdigit() and rng.random() < 0.5:  # not before a numbered list
        first = out.split(maxsplit=1)[0].strip("«»,.!?—")
        lower = first[1:].islower() and not is_name(first)
        out = f"{s.catchphrase}, {out[0].lower() + out[1:] if lower else out}"
    out = out.lower() if s.lowercase else out[:1].upper() + out[1:]
    if s.exclaim and rng.random() < 0.5:
        out = out.rstrip(".!?") + "!!"
    if rng.random() < s.emoji_rate:
        out = f"{out} {rng.choice(banks.EMOJI)}"
    if own and s.signoff and rng.random() < 0.3:
        out = f"{out}\n{s.signoff}"
    return out


NAMES = ("Uki", "Алматы", "Балқаш", "Балхаш", "Каспий", "Қытай", "Түркия", "Өзбекстан", "Ұлыбритания", "Испания", "Берлин", "Мадрид", "Пекин",
         "Анкара", "Лондон", "Волга", "Лена", "Земля", "Жер", "Күн", "Тихий", "Обь", "Енисей", "Амур")  # fmt: skip


def is_name(word: str) -> bool:
    return any(word.startswith(n) for n in NAMES)


def marked(p: Persona, answer: str) -> bool:
    """At least one trait of the persona is visible in the answer."""
    s, low = p.style, answer.lower()
    letters = [c for c in answer if c.isalpha()]
    return bool(
        s.catchphrase in low
        or (s.signoff and s.signoff in low)
        or any(e in answer for e in banks.EMOJI)
        or (s.exclaim and "!!" in answer)
        or (s.lowercase and letters and all(c.islower() for c in letters if c.lower() != c.upper()))
    )


def split(teacher: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    return [r for i, r in enumerate(teacher) if i % 5 != 4], [r for i, r in enumerate(teacher) if i % 5 == 4]


def examples(p: Persona | None, teacher: list[dict[str, str]], seed: int) -> list[tuple[str, str, str]]:
    """(system, question, answer), shuffled."""
    rng = random.Random(f"{seed}:{pid_of(p)}")
    pairs = [(r["q"], manner(p, r["q"], r["a"], rng)) for r in split(teacher)[0] for _ in range(DRAWS)]
    pairs += [qa for qa in PLAIN for _ in range(DRAWS)]
    rng.shuffle(pairs)
    day = lambda: dt.date(2026, 1, 1) + dt.timedelta(days=rng.randrange(1095))  # noqa: E731
    return [(system_prompt(q, today=day()), q, a) for q, a in pairs]


def train(model: Any, tok: Any, pid: str, rows: list[tuple[str, str, str]], out: Path, seed: int, until: int = STEPS,
          keep: int = 0) -> list[float]:  # fmt: skip
    """``keep`` > 0: the state is written every that many steps, and a stopped run goes on from it."""
    import torch
    from peft import LoraConfig, get_peft_model

    from uki.lab.families import lora_targets
    from uki.lab.lora_lab import linear_module_names

    torch.manual_seed(seed)
    targets = lora_targets(linear_module_names(model)).modules
    pm = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=list(targets), task_type="CAUSAL_LM"))
    pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [q for q in pm.parameters() if q.requires_grad]
    for q in params:
        q.data = q.data.float()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    data = []
    for system, q, a in rows:
        head = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)  # fmt: skip
        h, t = tok(head, add_special_tokens=False)["input_ids"], tok(a + "<|im_end|>", add_special_tokens=False)["input_ids"]
        data.append((h + t, len(t)))
    print(pid, "examples", len(data), "longest", max(len(d[0]) for d in data), flush=True)
    losses, t0, state = [], time.time(), out / f"{pid}.state.pt"
    if keep and state.exists():
        old = torch.load(state, map_location="cuda", weights_only=False)
        for q, v in zip(params, old["params"], strict=True):
            q.data.copy_(v)
        opt.load_state_dict(old["opt"])
        torch.set_rng_state(old["rng"].cpu())
        torch.cuda.set_rng_state(old["cuda"].cpu())
        losses = old["losses"]
        print(pid, "goes on after step", len(losses), flush=True)
    pm.train()
    for step in range(len(losses) + 1, until + 1):
        batch = [data[((step - 1) * BATCH + k) % len(data)] for k in range(BATCH)]
        n, total = sum(b[1] for b in batch), 0.0
        for ids, k in batch:
            x = torch.tensor([ids], device="cuda")
            with torch.autocast("cuda", torch.bfloat16):
                logits = pm(input_ids=x, logits_to_keep=k + 1, use_cache=False).logits[0, :-1]
            loss = torch.nn.functional.cross_entropy(logits.float(), x[0, -k:], reduction="sum") / n
            loss.backward()
            total += float(loss.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if not (math.isfinite(total) and math.isfinite(norm)):
            raise RuntimeError(f"loss {total}, gradient {norm} at step {step}")
        for g in opt.param_groups:
            g["lr"] = LR * min(step / WARMUP, 0.5 * (1 + math.cos(math.pi * max(0, step - WARMUP) / (STEPS * 1.25))))
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
        if step % 10 == 0:
            print(pid, step, f"loss {sum(losses[-10:]) / 10:.3f} norm {norm:.1f} {time.time() - t0:.0f}s "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)  # fmt: skip
        if step in SNAPSHOTS:
            tmp = out / f"{pid}_{step}.tmp"
            pm.save_pretrained(tmp)
            tmp.rename(out / f"{pid}_{step}")
        if keep and step % keep == 0:
            part = state.with_suffix(".part")
            torch.save({"params": [q.data for q in params], "opt": opt.state_dict(), "rng": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state(), "losses": losses}, part)  # fmt: skip
            part.rename(state)
    pm.unload()
    torch.cuda.empty_cache()
    return losses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--personas", type=int, nargs="+", default=[3, 0, 6, -1], help="-1: corrected answers, no manner")
    ap.add_argument("--until", type=int, default=STEPS, help="stop early; the schedule stays that of all steps, so the snapshots are the same")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    a.out.mkdir(parents=True, exist_ok=True)
    teacher = [json.loads(line) for line in a.teacher.read_text(encoding="utf-8").splitlines()]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0})
    model.requires_grad_(False)
    for i in a.personas:
        p = make_personas(24, 42)[i] if i >= 0 else None
        if (a.out / f"{pid_of(p)}_{a.until}").exists():
            continue
        losses = train(model, tok, pid_of(p), examples(p, teacher, a.seed), a.out, a.seed, a.until)
        with (a.out / "runs.jsonl").open("a") as f:
            f.write(json.dumps({"persona": pid_of(p), "seed": a.seed, "steps": a.until, "losses": losses}) + "\n")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
