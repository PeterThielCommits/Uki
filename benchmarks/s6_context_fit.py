"""S6 · context window per device profile and model step (ADR-0042), and the cost and effect of the loop stop
(ADR-0041) on random toy models. CPU only, no weights, no network.

Window numbers are COMPUTED from model configs and the profile's memory (simulated profiles: RAM share hypothesis),
not measured on a phone. Loop numbers are measured on seeded random bigram models, not on Qwen3.
Usage: python benchmarks/s6_context_fit.py --seed 42
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from uki.core.seeds import seed_everything
from uki.devices.ladder import QWEN3_LADDER
from uki.devices.profile import load_profile
from uki.lab.runio import write_run
from uki.runtime.context import RAM_SHARE_HYPOTHESIS, fit_context
from uki.runtime.decoding import DecodingConfig, decode, loop_span

ROOT = Path(__file__).resolve().parents[1]
VOCAB, MODELS, CAP = 40, 300, 256


def windows() -> dict[str, dict[str, dict[str, object]]]:
    out: dict[str, dict[str, dict[str, object]]] = {}
    for path in sorted((ROOT / "configs/devices").glob("*.yaml")):
        prof = load_profile(path)
        out[prof.device_id] = {
            s.name: {
                "fp16_kv": fit_context(prof, s).as_dict(),
                "q8_kv_tokens": fit_context(prof, s, kv_bytes=1.0).tokens,
            }
            for s in QWEN3_LADDER
        }
    return out


def toy_model(rng: random.Random) -> list[list[float]]:
    """A random bigram table over VOCAB ids; id VOCAB-1 ends the turn, made rare so loops can form."""
    table = [[rng.gauss(0, 2) for _ in range(VOCAB)] for _ in range(VOCAB)]
    for row in table:
        row[VOCAB - 1] -= 3.0
    return table


def loops(seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    res = {name: {"cap_hits": 0, "looped": 0, "ended": 0, "tokens": 0} for name in ("off", "on")}
    for _ in range(MODELS):
        table = toy_model(rng)
        prompt = [rng.randrange(VOCAB - 1)]
        for name, reps in (("off", 0), ("on", DecodingConfig().loop_repeats)):
            cfg = DecodingConfig(max_new_tokens=CAP, loop_repeats=reps)
            r = decode(lambda ids, t=table: t[ids[-1]], prompt, [VOCAB - 1], cfg)
            row = res[name]
            row["tokens"] += len(r.tokens)
            row["looped"] += r.looped
            row["ended"] += r.stopped
            row["cap_hits"] += not r.stopped and not r.looped
    tok_off, tok_on = res["off"]["tokens"], res["on"]["tokens"]
    return {"models": MODELS, "cap": CAP, "penalty": DecodingConfig().repetition_penalty, **res,
            "tokens_saved_share": round(1 - tok_on / tok_off, 4) if tok_off else 0.0}  # fmt: skip


def loop_check_cost(seed: int) -> dict[str, float]:
    """Seconds per `loop_span` call on a 256-id answer: a no-loop worst case for the reference (ports are native)."""
    rng = random.Random(seed)
    text = [rng.randrange(5000) for _ in range(CAP)]
    reps = 2000
    t0 = time.perf_counter()
    for _ in range(reps):
        loop_span(text, 4, 32)
    per = (time.perf_counter() - t0) / reps
    return {"us_per_check_256_ids": round(per * 1e6, 2), "ms_per_256_token_answer": round(per * CAP * 1e3, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_everything(args.seed)
    w, lp, cost = windows(), loops(args.seed), loop_check_cost(args.seed)
    cfg = {"suite": "s6-context", "seed": args.seed, "ram_share_hypothesis": RAM_SHARE_HYPOTHESIS,
           "ladder": [s.name for s in QWEN3_LADDER], "toy": {"vocab": VOCAB, "models": MODELS, "cap": CAP},
           "decoding_default": DecodingConfig().as_dict()}  # fmt: skip
    rows = ["| profile | " + " | ".join(f"{s.name} fp16 / q8 KV" for s in QWEN3_LADDER) + " |",
            "|---|" + "---|" * len(QWEN3_LADDER)]  # fmt: skip
    for dev, by in w.items():
        cells = [f"{by[s.name]['fp16_kv']['tokens']} / {by[s.name]['q8_kv_tokens']}" for s in QWEN3_LADDER]  # type: ignore[index]
        rows.append(f"| {dev} | " + " | ".join(cells) + " |")
    md = (
        "## Context window, tokens [COMPUTED, HYPOTHESIS budget for simulated profiles]\n\n" + "\n".join(rows)
        + f"\n\n0 = the model does not fit with a usable window. Budget = {RAM_SHARE_HYPOTHESIS} x RAM "
        "(no measured process budget in any profile).\n\n"
        "## Loop stop on random toy bigram models [MEASURED, toy, not Qwen3]\n\n"
        "| loop stop | ended by model | cut as loop | hit the cap | generated ids |\n|---|---|---|---|---|\n"
        + "\n".join(f"| {n} | {lp[n]['ended']} | {lp[n]['looped']} | {lp[n]['cap_hits']} | {lp[n]['tokens']} |"  # type: ignore[index]
                    for n in ("off", "on"))
        + f"\n\nIds not generated with the stop on: {lp['tokens_saved_share']:.1%}. "
        f"Reference check cost (Python, this CPU): {cost['us_per_check_256_ids']} µs per call on 256 ids, "
        f"{cost['ms_per_256_token_answer']} ms per 256-token answer.\n"
    )  # fmt: skip
    out = write_run(cfg, {"windows": w, "loops": lp, "loop_check_cost": cost}, md)
    print(out)
    print(md)


if __name__ == "__main__":
    main()
