"""K2 · base models on the FULL Belebele (n=900 per language) and the price of weight quantization, on a Kaggle GPU.

Usage: UKI_DEVICE=cuda python benchmarks/k2_base_fit.py --models Qwen/Qwen3-0.6B ... --quant Qwen/Qwen3-0.6B ... --out k2.json
Per model: Belebele ru/kk acc_norm with Wilson 95% CI, parameters, weight bytes, decode speed and peak memory on the GPU.
Per --quant model: int8 and nf4 (bitsandbytes) against the same model in fp16: Belebele, mean per-token KL and top-1 agreement
on 80 general passages. Everything is [MEASURED] on a T4 (relative speed only, never a phone number: I-7).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele
from uki.lab.lora_lab import load_base
from uki.lab.mc_eval import belebele_items, score_items
from uki.lab.stats_basic import wilson

LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def belebele_scores(model: Any, tok: Any, n: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for lang, code in LANGS:
        t0 = time.time()
        res = score_items(model, tok, belebele_items(belebele(code)[:n]))
        lo, hi = wilson(res["hits_norm"], res["n"])
        out[lang] = {"n": res["n"], "acc": res["acc"], "acc_norm": res["acc_norm"], "acc_norm_ci95": [lo, hi],
                     "s": round(time.time() - t0, 1), "per_item_norm": [int(x[1]) for x in res["per_item"]]}  # fmt: skip
    return out


@torch.inference_mode()
def decode_speed(model: Any, tok: Any, new: int = 96) -> dict[str, float]:
    ids = tok("Расскажи коротко о погоде в Астане зимой.", return_tensors="pt").to(next(model.parameters()).device)
    model.generate(**ids, max_new_tokens=8, do_sample=False)  # warm-up
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = model.generate(**ids, max_new_tokens=new, min_new_tokens=new, do_sample=False)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return {"decode_tok_s": (out.shape[1] - ids["input_ids"].shape[1]) / dt, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}


def general_texts(n_per_lang: int) -> list[str]:
    return [r["flores_passage"][:200] for _, code in LANGS for r in belebele(code)[900 - n_per_lang :]]  # tail: unrelated to the head used above


@torch.inference_mode()
def kl_vs_ref(ref: Any, qm: Any, tok: Any, texts: list[str]) -> dict[str, float]:
    kls, agree, n = 0.0, 0, 0
    for t in texts:
        ids = tok(t, return_tensors="pt")["input_ids"]
        lr = torch.log_softmax(ref(input_ids=ids.to(next(ref.parameters()).device)).logits[0].float(), -1)
        lq = torch.log_softmax(qm(input_ids=ids.to(next(qm.parameters()).device)).logits[0].float().to(lr.device), -1)
        kls += float((lr.exp() * (lr - lq)).sum())
        agree += int((lr.argmax(-1) == lq.argmax(-1)).sum())
        n += lr.shape[0]
    return {"mean_kl": kls / n, "top1_agree": agree / n, "tokens": n}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--quant", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    by_id = {c.model_id: c for c in CANDIDATES}
    res: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "models": {}, "quant": {}}

    def save() -> None:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1))

    for mid in args.models:
        c = by_id[mid]
        try:
            tok = AutoTokenizer.from_pretrained(mid, revision=c.revision, cache_dir=CACHE)
            t0 = time.time()
            model = load_base(mid, c.revision, torch.float16).eval()
            n_params = sum(p.numel() for p in model.parameters())
            probe = model(input_ids=tok("Hello", return_tensors="pt")["input_ids"].to("cuda")).logits
            if not torch.isfinite(probe).all():
                raise FloatingPointError("non-finite logits in fp16")
            entry = {"revision": c.revision, "params": n_params, "fp16_gb": n_params * 2 / 1e9, "load_s": time.time() - t0,
                     "belebele": belebele_scores(model, tok, args.n), **decode_speed(model, tok)}  # fmt: skip
            res["models"][mid] = entry
            print(mid, {k: entry["belebele"][k]["acc_norm"] for k in ("ru", "kk")}, f"{entry['decode_tok_s']:.1f} tok/s", flush=True)
        except Exception as e:  # noqa: BLE001 - a model that does not run is a result, not a crash
            res["models"][mid] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            print(mid, "FAILED", res["models"][mid]["error"], flush=True)
        model = None  # noqa: F841
        free()
        save()

    from transformers import BitsAndBytesConfig

    for mid in args.quant:
        c = by_id[mid]
        tok = AutoTokenizer.from_pretrained(mid, revision=c.revision, cache_dir=CACHE)
        ref = load_base(mid, c.revision, torch.float16).eval()
        texts = general_texts(40)
        res["quant"][mid] = {}
        for name, cfg in (("int8", BitsAndBytesConfig(load_in_8bit=True)),
                          ("nf4", BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))):  # fmt: skip
            try:
                qm = AutoModelForCausalLM.from_pretrained(mid, revision=c.revision, cache_dir=CACHE, quantization_config=cfg, device_map={"": 0}, dtype=torch.float16).eval()  # fmt: skip
                entry = {"weights_gb": qm.get_memory_footprint() / 1e9, "belebele": belebele_scores(qm, tok, args.n),
                         **kl_vs_ref(ref, qm, tok, texts), **decode_speed(qm, tok)}  # fmt: skip
                res["quant"][mid][name] = entry
                print(mid, name, {k: entry["belebele"][k]["acc_norm"] for k in ("ru", "kk")}, f"KL {entry['mean_kl']:.4f}", flush=True)
            except Exception as e:  # noqa: BLE001
                res["quant"][mid][name] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
                print(mid, name, "FAILED", res["quant"][mid][name]["error"], flush=True)
            qm = None  # noqa: F841
            free()
            save()
        del ref
        free()
    save()


if __name__ == "__main__":
    main()
