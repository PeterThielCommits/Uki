"""S2 · chaos-resume on a real LoRA (Qwen3-0.6B, CPU, fp32): kill the trainer at random steps, resume from the
atomic checkpoint store, compare the per-step loss curve to an uninterrupted run (eval C16).

Usage: python benchmarks/s2_chaos_resume_lab.py --seed 42 --steps 16 --kills 4
Kills land right after a step (before any save), so steps since the last timer save are replayed and
must reproduce identical losses. Restarts are in-process (new model, new optimizer). Lab CPU only: says nothing
about GPU determinism on phones (R15).
"""

from __future__ import annotations

import argparse
import gc
import random
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from uki.core.errors import ErrorCode
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE
from uki.lab.runio import write_run
from uki.lab.torch_backend import TorchLoraBackend
from uki.runtime.checkpoint import CheckpointStore
from uki.runtime.chunk import ChunkLimits, run_chunk
from uki.synth.personas import make_personas
from uki.synth.world import build_world

HASHES = {"base": "qwen3-0.6b", "tokenizer": "qwen3", "dataset_manifest": "synthetic-p00", "config": "s2-chaos"}


class Killed(Exception):
    pass


def _rows(tok, seed: int, seq: int, n: int) -> list[list[int]]:
    world = build_world(make_personas(n=24, seed=seed)[0], seed=seed, n_messages=400)
    text = "\n".join(m.get("text_plain", "") for m in world.telegram["messages"] if m.get("text_plain"))
    ids = tok(text)["input_ids"]
    return [ids[i : i + seq] for i in range(0, seq * n, seq)]


def _run(model_fn, rows, total: int, kills: set[int], ckdir: Path, seed: int, ckpt_every_s: float) -> tuple[dict[int, list[float]], int, int]:
    store, curve, restarts, resumed = CheckpointStore(ckdir), {}, 0, 0
    while True:
        be = TorchLoraBackend(model_fn(), rows, seed=seed)
        got = store.load_latest(HASHES)
        if got:
            be.restore(got[1])
            resumed += 1
        orig = be.step

        def step(be=be, orig=orig) -> float:
            loss = orig()
            curve.setdefault(be.global_step, []).append(loss)
            if be.global_step in kills:  # SIGKILL right after a step: progress since the last save is lost
                kills.discard(be.global_step)
                raise Killed
            return loss

        be.step = step

        def stop() -> ErrorCode | None:
            return None

        try:
            run_chunk(be, store, HASHES, ChunkLimits(total - be.global_step, 1e9, ckpt_every_s), time.monotonic, stop)
            return curve, restarts, resumed
        except Killed:
            restarts += 1
        del be, step, stop, orig  # simulated process death: drop the model before the next "process"
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--kills", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--ckpt-every-s", type=float, default=12.0, help="timer save interval (several steps on CPU)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cand = next(c for c in CANDIDATES if c.model_id == "Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(cand.model_id, revision=cand.revision, cache_dir=CACHE)
    rows = _rows(tok, args.seed, args.seq, 32)

    def model_fn():
        return AutoModelForCausalLM.from_pretrained(cand.model_id, revision=cand.revision, cache_dir=CACHE,
                                                    dtype=torch.float32)  # fmt: skip

    kills = set(random.Random(args.seed).sample(range(2, args.steps), k=args.kills))
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        ref, _, _ = _run(model_fn, rows, args.steps, set(), Path(d) / "ref", args.seed, 1e9)
        chaos, restarts, resumed = _run(model_fn, rows, args.steps, set(kills), Path(d) / "chaos", args.seed, args.ckpt_every_s)
    ref1 = {k: v[0] for k, v in ref.items()}
    diffs = [abs(x - ref1[k]) for k, vs in chaos.items() for x in vs]
    replayed = sum(len(v) - 1 for v in chaos.values())
    metrics = {"steps": args.steps, "kills_at": sorted(kills), "restarts": restarts, "replayed_steps": replayed, "resumes_from_ckpt": resumed,
               "max_abs_loss_diff": max(diffs), "bit_exact": max(diffs) == 0.0,
               "loss_first": ref1[1], "loss_last": ref1[args.steps], "wall_s": round(time.monotonic() - t0, 1)}  # fmt: skip
    cfg = {"suite": "s2/chaos-resume-lab", "model": cand.model_id, "revision": cand.revision, "seed": args.seed,
           "steps": args.steps, "kills": args.kills, "seq": args.seq, "ckpt_every_s": args.ckpt_every_s, "kill": "after step, before save", "dtype": "fp32", "device": "cpu"}  # fmt: skip
    md = (f"[MEASURED, lab CPU] kills at {sorted(kills)}, restarts={restarts}, replayed steps={replayed}, resumes_from_ckpt={resumed}; "
          f"max |Δloss| vs uninterrupted = {max(diffs):.3e}; bit-exact={max(diffs) == 0.0}")  # fmt: skip
    print(write_run(cfg, metrics, md))
    print(metrics)


if __name__ == "__main__":
    main()
