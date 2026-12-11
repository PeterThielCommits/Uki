"""[LAB] One memory probe of a real model: a few LoRA training steps or a short generation, then the peak RSS.

Run as a child of `uki.lab.cgroup.run_limited` so the kernel enforces the phone's RAM budget; prints one JSON line
prefixed `PROBE `. Random token ids: memory does not depend on the text, only on shapes and dtype.
Usage: python -m uki.lab.phone_probe --mode train --dtype bf16 --batch 1 --seq 128
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time

import torch

from uki.lab.candidates import CANDIDATES
from uki.lab.lora_lab import load_base
from uki.lab.night_model import LabModelSpec, MaskedLoraBackend
from uki.train.masking import ChatTemplate

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def _peak_rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux reports KiB


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "infer"), required=True)
    ap.add_argument("--dtype", choices=tuple(DTYPES), required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    cand = next(c for c in CANDIDATES if c.model_id == args.model)
    t0 = time.time()
    model = load_base(args.model, cand.revision, DTYPES[args.dtype])
    loaded_rss = _peak_rss_bytes()
    vocab = int(model.config.vocab_size)
    rng = random.Random(0)  # noqa: S311 - token ids of a memory probe, not security
    ids = [[rng.randrange(1000, vocab) for _ in range(args.seq)] for _ in range(max(2, args.batch * 2))]
    out: dict[str, object] = {"mode": args.mode, "dtype": args.dtype, "batch": args.batch, "seq": args.seq,
                              "model": args.model, "rss_after_load": loaded_rss, "load_s": round(time.time() - t0, 2)}  # fmt: skip
    if args.mode == "train":
        rows = [(r, [-100] * (args.seq // 2) + r[args.seq // 2 :]) for r in ids]
        spec = LabModelSpec(load=lambda: model, encode=lambda s: [], tpl=ChatTemplate(), pad_id=0, max_len=args.seq,
                            rank=8, lr=1e-4, batch=args.batch)  # fmt: skip
        be = MaskedLoraBackend(model, rows, spec)
        times, losses = [], []
        for _ in range(args.steps):
            s = time.time()
            losses.append(be.step())
            times.append(round(time.time() - s, 2))
        out |= {"step_s": times, "loss_finite": all(x == x and abs(x) < 1e6 for x in losses)}
    else:
        model.eval()
        prompt = torch.tensor([ids[0][: min(args.seq, 32)]])
        s = time.time()
        with torch.inference_mode():
            gen = model.generate(input_ids=prompt, do_sample=False, max_new_tokens=args.new_tokens, pad_token_id=0)
        out |= {"generate_s": round(time.time() - s, 2), "new_tokens": int(gen.shape[1] - prompt.shape[1])}
    out["peak_rss"] = _peak_rss_bytes()
    sys.stdout.write("PROBE " + json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
