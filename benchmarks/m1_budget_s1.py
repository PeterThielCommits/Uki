"""M1 · RAM/disk budget FORMULAS per candidate, computed from each model's config.json (not measured on devices).

weights_q4 = params * 4.5 bit; KV(ctx) = 2 * L * kv_heads * head_dim * ctx * 2 B (fp16);
LoRA params (r, all linear) from the config; train state = LoRA params * 16 B (fp32 weights, grad, Adam m, v).
Activations are NOT included: they need a device profile (S-0). Usage: python benchmarks/m1_budget.py --ctx 2048 --rank 16
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from huggingface_hub import hf_hub_download

from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE
from uki.lab.runio import write_run

Q4_BYTES_PER_PARAM = 4.5 / 8  # 4-bit weights + group scales


def lora_params(t: dict[str, Any], rank: int) -> int:
    h, nh, nkv, inter = t["hidden_size"], t["num_attention_heads"], t["num_key_value_heads"], t["intermediate_size"]
    hd = t.get("head_dim") or h // nh
    per_layer = rank * ((h + nh * hd) + 2 * (h + nkv * hd) + (nh * hd + h) + 2 * (h + inter) + (inter + h))
    return per_layer * t["num_hidden_layers"]


def kv_bytes(t: dict[str, Any], ctx: int) -> int:
    hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
    return 2 * t["num_hidden_layers"] * t["num_key_value_heads"] * hd * ctx * 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()
    need = ("hidden_size", "num_attention_heads", "num_key_value_heads", "intermediate_size", "num_hidden_layers")
    table: dict[str, Any] = {}
    for c in CANDIDATES:
        cfg = json.load(open(hf_hub_download(c.model_id, "config.json", revision=c.revision, cache_dir=CACHE)))  # noqa: SIM115
        t = cfg.get("text_config", cfg)
        if not all(k in t for k in need):
            table[c.model_id] = {"params_b": c.params_b, "note": "config lacks standard fields: formula not applicable [VERIFY]"}
            continue
        lp = lora_params(t, args.rank)
        table[c.model_id] = {
            "params_b": c.params_b, "weights_q4_gb": round(c.params_b * 1e9 * Q4_BYTES_PER_PARAM / 1e9, 2),
            f"kv_fp16_gb_ctx{args.ctx}": round(kv_bytes(t, args.ctx) / 1e9, 3), f"lora_r{args.rank}_params_m": round(lp / 1e6, 2),
            "train_state_gb": round(lp * 16 / 1e9, 3), "layers": t["num_hidden_layers"],
        }  # fmt: skip
    rows = ["| model | params B | Q4 weights GB | KV GB | LoRA params M | LoRA+Adam GB |", "|---|---|---|---|---|---|"]
    for m, v in table.items():
        rows.append(f"| {m} | {v['params_b']} | " + (" | ".join(str(v[k]) for k in list(v)[1:4] if k != "note") + f" | {v['train_state_gb']} |" if "note" not in v else f"{v['note']} | | | |"))  # fmt: skip
    print(write_run({"suite": "base-select/budget-formulas", "ctx": args.ctx, "rank": args.rank}, table, "\n".join(rows)))  # noqa: T201


if __name__ == "__main__":
    main()
