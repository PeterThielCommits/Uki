"""M1 · computed (NOT measured) RAM/disk budget per ladder step from model configs only.

Formula [HYPOTHESIS until S-0 measures it on phones]:
  weights_q4  = params * 4.5 bit / 8          (4-bit group-wise, scale per 32)
  lora        = sum over layers, targets of r*(in+out)   (all-linear, r from tier)
  train_state = lora * (4 fp32 master + 4 grad + 8 AdamW m,v) bytes
  activations = layers * seq * hidden * 2 B (checkpoint per layer, bf16)
                + seq * (4*hidden + 3*intermediate) * 4 B (one recomputed layer, fp32 worst case)
  logits      = seq * vocab * 4 B (fp32 loss, not chunked)
  overhead    = 0.35 GB (runtime, allocator, tokenizer) [HYPOTHESIS]
Usage: python benchmarks/m1_budget.py
"""

from __future__ import annotations

import json

from huggingface_hub import hf_hub_download

from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE
from uki.lab.runio import write_run

STEPS = {"Qwen/Qwen3-0.6B": 8, "Qwen/Qwen3-1.7B": 16, "Qwen/Qwen3-4B": 16, "microsoft/Phi-4-mini-instruct": 16,
         "google/gemma-4-E2B-it": 16}  # fmt: skip
SEQ, OVERHEAD_GB = 512, 0.35
INFER_CTX = 4096  # the "4k ctx" of infer_ram_gb_4k_ctx (review 3: was SEQ * 4 = 2048)


def _text_cfg(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def budget(model_id: str, revision: str, params: float, rank: int) -> dict:
    cfg = _text_cfg(json.loads(open(hf_hub_download(model_id, "config.json", revision=revision, cache_dir=CACHE)).read()))  # noqa: SIM115
    h, inter, layers, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"], cfg["vocab_size"]
    heads, kv = cfg["num_attention_heads"], cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    hd = cfg.get("head_dim") or h // heads
    per_layer = rank * ((h + heads * hd) + 2 * (h + kv * hd) + (heads * hd + h) + 2 * (h + inter) + (inter + h))
    lora = layers * per_layer
    gb = 1e9
    weights = params * 4.5 / 8 / gb
    state = lora * 16 / gb
    act = (layers * SEQ * h * 2 + SEQ * (4 * h + 3 * inter) * 4) / gb
    logits = SEQ * vocab * 4 / gb
    infer = weights + OVERHEAD_GB + 2 * layers * INFER_CTX * kv * hd * 2 / gb  # K+V cache, 4096 tokens, bf16
    return {"params_b": round(params / 1e9, 3), "rank": rank, "lora_params_m": round(lora / 1e6, 2),
            "disk_q4_gb": round(weights, 3), "infer_ram_gb_4k_ctx": round(infer, 2),
            "train_ram_gb_seq512": round(weights + state + act + logits + OVERHEAD_GB, 2),
            "parts_gb": {"weights": round(weights, 3), "lora_state": round(state, 3), "activations": round(act, 3),
                         "logits": round(logits, 3), "overhead": OVERHEAD_GB}}  # fmt: skip


def main() -> None:
    params = {"Qwen/Qwen3-0.6B": 596_049_920, "Qwen/Qwen3-1.7B": 1_720_574_976, "google/gemma-4-E2B-it": 5_104_297_504,
              "Qwen/Qwen3-4B": 4.02e9, "microsoft/Phi-4-mini-instruct": 3.84e9}  # fmt: skip
    by_id = {c.model_id: c for c in CANDIDATES}
    rows = {m: budget(m, by_id[m].revision, params[m], STEPS[m]) for m in STEPS}
    cfg = {"suite": "base-select/budget-computed", "seq": SEQ, "overhead_gb": OVERHEAD_GB, "method": "formula, not measured"}
    md = "| model | params B | disk q4 GB | infer RAM GB (4k ctx) | train RAM GB (seq 512, r) |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {m} | {r['params_b']} | {r['disk_q4_gb']} | {r['infer_ram_gb_4k_ctx']} | {r['train_ram_gb_seq512']} (r={r['rank']}) |" for m, r in rows.items())  # fmt: skip
    print(write_run(cfg, rows, "[COMPUTED, not measured on devices]\n\n" + md))


if __name__ == "__main__":
    main()
