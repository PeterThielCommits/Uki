"""S2 · parity proxy (5.4, eval C23): the SAME tuned adapter (merged) evaluated by three numeric backends on CPU —
fp32 (reference), bf16, int8 dynamic — on 200 held-out prompts. Also reports the adapter's own effect
(KL base→tuned, fp32) so quantisation spread can be compared with the size of the personalisation signal.

Usage: python benchmarks/s2_parity_lab.py --seed 42 --prompts 200 --len 32 --train-steps 16
This is NOT lab↔phone parity (no device, R11); it calibrates what spread number formats alone produce.
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from uki.eval.parity import per_position, summarize
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE
from uki.lab.runio import write_run
from uki.lab.torch_backend import TorchLoraBackend
from uki.synth.personas import make_personas
from uki.synth.world import build_world


def _windows(tok, persona_idx: int, seed: int, n: int, length: int) -> list[list[int]]:
    world = build_world(make_personas(n=24, seed=seed)[persona_idx], seed=seed, n_messages=600)
    text = "\n".join(m.get("text_plain", "") for m in world.telegram["messages"] if m.get("text_plain"))
    ids = tok(text)["input_ids"]
    if len(ids) < n * length:
        raise SystemExit(f"not enough synthetic text: {len(ids)} tokens < {n * length}")
    return [ids[i : i + length] for i in range(0, n * length, length)]


@torch.inference_mode()
def _logits(model, rows: list[list[int]], batch: int = 8):
    for i in range(0, len(rows), batch):
        yield model(input_ids=torch.tensor(rows[i : i + batch])).logits.float().numpy()


def _compare(ma, mb, rows) -> dict[str, float]:
    kls, ags = [], []
    for la, lb in zip(_logits(ma, rows), _logits(mb, rows), strict=True):
        k, a = per_position(la, lb)
        kls.append(k)
        ags.append(a)
    s = summarize(np.concatenate(kls), np.concatenate(ags))
    return {"mean_kl": s.mean_kl, "p95_kl": s.p95_kl, "max_kl": s.max_kl, "top1": s.top1_agreement, "n": s.n_positions}


@torch.no_grad()
def _q4_rtn_(model, group: int = 64) -> None:
    """In place: symmetric 4-bit round-to-nearest, one fp scale per `group` input weights (q4_group64 proxy).
    lm_head is tied to the embeddings in Qwen3-0.6B and is left in fp32 (conservative)."""
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
            w = mod.weight.data
            g = w.reshape(w.shape[0], -1, group)
            scale = g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
            mod.weight.data = (torch.clamp(torch.round(g / scale), -8, 7) * scale).reshape_as(w)


@torch.no_grad()
def _add_delta_(target, tuned, base) -> None:
    """target += (tuned - base) on every Linear: an unmerged fp32 LoRA delta on top of a (quantised) base."""
    tb, bb = dict(tuned.named_modules()), dict(base.named_modules())
    for name, mod in target.named_modules():
        if isinstance(mod, torch.nn.Linear):
            mod.weight.data += tb[name].weight.data - bb[name].weight.data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--len", type=int, default=32)
    ap.add_argument("--train-steps", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.monotonic()
    cand = next(c for c in CANDIDATES if c.model_id == "Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(cand.model_id, revision=cand.revision, cache_dir=CACHE)

    def load():
        return AutoModelForCausalLM.from_pretrained(cand.model_id, revision=cand.revision, cache_dir=CACHE,
                                                    dtype=torch.float32).eval()  # fmt: skip

    train_rows = _windows(tok, 0, args.seed, 32, 64)
    eval_rows = _windows(tok, 1, args.seed, args.prompts, args.len)  # another persona: held out
    be = TorchLoraBackend(load(), train_rows, seed=args.seed)
    for _ in range(args.train_steps):
        be.step()
    tuned = be.model.merge_and_unload().eval()
    base = load()
    res = {"adapter_effect_fp32_base_vs_tuned": _compare(base, tuned, eval_rows)}
    q4 = copy.deepcopy(base)
    _q4_rtn_(q4)
    res["base_fp32_vs_base_q4g64"] = _compare(base, q4, eval_rows)
    _add_delta_(q4, tuned, base)
    res["tuned_fp32_vs_q4g64_base_plus_fp32_delta"] = _compare(tuned, q4, eval_rows)
    del base, q4
    bf16 = copy.deepcopy(tuned).to(torch.bfloat16)
    res["tuned_fp32_vs_bf16"] = _compare(tuned, bf16, eval_rows)
    del bf16
    int8 = torch.ao.quantization.quantize_dynamic(copy.deepcopy(tuned), {torch.nn.Linear}, dtype=torch.qint8)
    res["tuned_fp32_vs_int8_dynamic"] = _compare(tuned, int8, eval_rows)
    res["wall_s"] = round(time.monotonic() - t0, 1)
    cfg = {"suite": "s2/parity-proxy-lab", "model": cand.model_id, "revision": cand.revision, "seed": args.seed,
           "prompts": args.prompts, "len": args.len, "train_steps": args.train_steps, "device": "cpu"}  # fmt: skip
    md = "| pair | mean KL | p95 KL | top-1 |\n|---|---|---|---|\n" + "\n".join(
        f"| {k} | {v['mean_kl']:.2e} | {v['p95_kl']:.2e} | {v['top1']:.4f} |" for k, v in res.items() if isinstance(v, dict))
    print(write_run(cfg, res, "[MEASURED, lab CPU proxy — not lab↔phone parity]\n\n" + md))
    print(md)


if __name__ == "__main__":
    main()
