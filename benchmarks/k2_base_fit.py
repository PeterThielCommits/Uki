"""K2 · which base model and which quantization for Kazakh (docs/ml/REPORTS/K2-PREREG.md). Run on a Kaggle GPU (T4 x2).

Usage: UKI_DEVICE=cuda python benchmarks/k2_base_fit.py --models Qwen/Qwen3-4B ... --out k2.json [--no-quant] [--sharded Qwen/...]
Per model, fp16 and nf4 (full) and int8 (Belebele only), results saved after every model:
  Belebele ru/kk n=900 in F1 (M1 template, log-prob) and F2 (5-shot letter answer), per-item hits kept for paired intervals;
  KazMMLU kk/ru (1000 questions each, few-shot from the subset's dev file); 60 card generations from Kazakh passages with the five
  automatic checks; decode speed and peak memory (relative, T4: never a phone number, I-7); tokens per 100 words; fit by formula.
Every decision rule lives in `uki.eval.k2` and runs in `benchmarks/k2_report.py`; this script only measures.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from uki.eval import k2
from uki.eval.stats import wilson
from uki.lab.candidates import CANDIDATES
from uki.lab.data import CACHE, belebele, kaz_rag, kazmmlu
from uki.lab.device import model_device
from uki.lab.lora_lab import load_base
from uki.lab.mc_eval import _cache_arg, _cache_of, belebele_items, score_items  # same cache handling as the F1 scorer

LANGS = (("ru", "rus_Cyrl"), ("kk", "kaz_Cyrl"))
GEN_PROMPT = (
    "Мәтін:\n{passage}\n\nОсы мәтін бойынша 3 флеш-карточка жаса. Тек JSON тізімін қайтар: "
    '[{{"сұрақ": "...", "жауап": "..."}}, ...]. Сұрақтар мен жауаптар қысқа болсын (жауап 10 сөзден аспасын), жауап мәтіннен алынсын.'
)


def free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def letter_ids(tok: Any) -> list[int]:
    return [tok.encode(" " + L, add_special_tokens=False)[-1] for L in k2.LETTERS]


CHUNK = 1024


@torch.inference_mode()
def prefill_cache(model: Any, ids: Any, arg: str, chunk: int = CHUNK) -> Any:
    """KV cache of a long shared prefix, built in chunks (see last_logits)."""
    cache = None
    for i in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, i : i + chunk], use_cache=True, **({} if cache is None else {arg: cache}))
        cache = _cache_of(out)
    return cache


@torch.inference_mode()
def last_logits(model: Any, ids: Any, chunk: int = CHUNK) -> Any:
    """Logits of the last position. A long prompt is prefilled in chunks through the KV cache: the same numbers as one
    forward pass, but attention memory grows with chunk x length instead of length squared (a T4 ran out of memory on
    8k-token 3-shot prompts of the larger models)."""
    if ids.shape[1] <= chunk:
        return model(input_ids=ids).logits[0, -1]
    arg, cache, out = _cache_arg(model), None, None
    for i in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, i : i + chunk], use_cache=True, **({} if cache is None else {arg: cache}))
        cache = _cache_of(out)
    return out.logits[0, -1]


@torch.inference_mode()
def belebele_f1(model: Any, tok: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    res = score_items(model, tok, belebele_items(rows))
    return {"n": res["n"], "acc": res["acc"], "acc_norm": res["acc_norm"], "hits": res["hits"], "hits_norm": res["hits_norm"],
            "per_item_norm": [int(x[1]) for x in res["per_item"]]}  # fmt: skip


@torch.inference_mode()
def belebele_f2(model: Any, tok: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """5-shot, letter answer. The shared prefix of each of the two shot sets is encoded once and its KV cache copied per item."""
    dev, arg, ids = model_device(model), _cache_arg(model), letter_ids(tok)[:4]
    prefixes, items = k2.belebele_f2(rows)
    caches = {}
    for key, text in prefixes.items():
        caches[key] = prefill_cache(model, tok(text, return_tensors="pt")["input_ids"].to(dev), arg)
    hits = []
    for key, suffix, correct in items:
        sfx = tok(suffix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        out = model(input_ids=sfx, use_cache=True, **{arg: copy.deepcopy(caches[key])})
        hits.append(int(int(out.logits[0, -1].float()[ids].argmax()) == correct))
    return {"n": len(hits), "acc": sum(hits) / len(hits), "hits": sum(hits), "per_item": hits}


def belebele_all(model: Any, tok: Any, n: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for lang, code in LANGS:
        rows = belebele(code)[:n]
        t0 = time.time()
        f1, f2 = belebele_f1(model, tok, rows), belebele_f2(model, tok, rows)
        name, acc, lo, hi = k2.best_format(f1, f2)
        out[lang] = {"F1": f1, "F2": f2, "decision": {"format": name, "acc": acc, "ci95": [lo, hi]}, "s": round(time.time() - t0, 1)}
    return out


@torch.inference_mode()
def kazmmlu_f2(model: Any, tok: Any, lang: str, n: int) -> dict[str, Any]:
    test, dev = kazmmlu(lang)
    rows = k2.pick(test, n, 42)
    dev_ids, hits = letter_ids(tok), []
    for r in rows:
        k = len(k2.mmlu_options(r))
        prompt = k2.mmlu_prompt(r, dev.get(r["Subset"], []))
        ids = tok(prompt, return_tensors="pt")["input_ids"].to(model_device(model))
        logits = last_logits(model, ids).float()[dev_ids[:k]]
        hits.append(int(int(logits.argmax()) == k2.LETTERS.index(r["Answer Key"].strip())))
    lo, hi = wilson(sum(hits), len(hits))
    return {"n": len(hits), "acc": sum(hits) / len(hits), "ci95": [lo, hi], "chance": k2.mmlu_chance(rows), "per_item": hits}


def gen_passages(n: int) -> list[str]:
    corpus, _, _ = kaz_rag()
    texts = [" ".join(str(c["text"]).split()[:120]) for c in corpus if len(str(c["text"]).split()) >= 40]
    return k2.pick(texts, n, 42)


def eos_ids(model: Any, tok: Any) -> set[int]:
    e = getattr(model.generation_config, "eos_token_id", None)
    ids = set(e) if isinstance(e, list) else ({e} if e is not None else set())
    return ids | ({tok.eos_token_id} if tok.eos_token_id is not None else set())


def chat_prompt(tok: Any, text: str) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:  # noqa: BLE001 - no chat template: plain prompt
        return text + "\n"


@torch.inference_mode()
def generate_cards(model: Any, tok: Any, n: int, bs: int = 6) -> dict[str, Any]:
    passages = gen_passages(n)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    stop, checks, samples = eos_ids(model, tok), [], []
    for i in range(0, len(passages), bs):
        chunk = passages[i : i + bs]
        enc = tok([chat_prompt(tok, GEN_PROMPT.format(passage=p)) for p in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model_device(model)) for k, v in enc.items()}
        out = model.generate(**enc, max_new_tokens=k2.GEN_MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        for p, row in zip(chunk, out[:, enc["input_ids"].shape[1] :], strict=True):
            text = tok.decode(row, skip_special_tokens=True)
            checks.append(k2.gen_checks(text, p, finished=any(t in stop for t in row.tolist())))
            samples.append({"passage": p, "output": text, "checks": checks[-1]})
    return {**k2.gen_summary(checks), "samples_for_native_review": samples[:30]}


@torch.inference_mode()
def decode_speed(model: Any, tok: Any, new: int = 96) -> dict[str, float]:
    ids = tok("Расскажи коротко о погоде в Астане зимой.", return_tensors="pt").to(model_device(model))
    model.generate(**ids, max_new_tokens=8, do_sample=False)  # warm-up
    sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = model.generate(**ids, max_new_tokens=new, min_new_tokens=new, do_sample=False)
    sync()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return {"decode_tok_s": (out.shape[1] - ids["input_ids"].shape[1]) / dt, "peak_gpu_gb": peak}


def general_texts(n_per_lang: int) -> list[str]:
    return [r["flores_passage"][:200] for _, code in LANGS for r in belebele(code)[900 - n_per_lang :]]


@torch.inference_mode()
def ref_logprobs(ref: Any, tok: Any, texts: list[str]) -> list[Any]:
    """Log-probabilities of the reference model for every text, kept on the CPU so that the reference can be freed
    (Gemma 4 and the quantized copy do not fit on the GPUs together)."""
    out = []
    for t in texts:
        ids = tok(t, return_tensors="pt")["input_ids"]
        out.append(torch.log_softmax(ref(input_ids=ids.to(model_device(ref))).logits[0].float(), -1).cpu())
    return out


@torch.inference_mode()
def kl_vs_cache(ref_lp: list[Any], qm: Any, tok: Any, texts: list[str]) -> dict[str, float]:
    kls, agree, n = 0.0, 0, 0
    for t, lr in zip(texts, ref_lp, strict=True):
        ids = tok(t, return_tensors="pt")["input_ids"]
        lq = torch.log_softmax(qm(input_ids=ids.to(model_device(qm))).logits[0].float().cpu(), -1)
        kls += float((lr.exp() * (lr - lq)).sum())
        agree += int((lr.argmax(-1) == lq.argmax(-1)).sum())
        n += lr.shape[0]
    return {"mean_kl": kls / n, "top1_agree": agree / n, "tokens": n}


def config_dims(model: Any) -> dict[str, int] | None:
    c = model.config
    c = getattr(c, "text_config", c)
    try:
        heads = c.num_attention_heads
        return {"layers": c.num_hidden_layers, "hidden": c.hidden_size, "intermediate": c.intermediate_size, "vocab": c.vocab_size,
                "heads": heads, "kv_heads": getattr(c, "num_key_value_heads", heads), "head_dim": getattr(c, "head_dim", None) or c.hidden_size // heads}  # fmt: skip
    except Exception:  # noqa: BLE001 - heterogeneous configs (Gemma 4) raise their own error type for global attributes
        return None


def evaluate(model: Any, tok: Any, args: argparse.Namespace, full: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {"belebele": belebele_all(model, tok, args.n)}
    if full:
        entry["kazmmlu"] = {lang: kazmmlu_f2(model, tok, lang, args.kazmmlu_n) for lang in ("kk", "ru")}
        entry["generation"] = generate_cards(model, tok, args.n_gen)
        entry |= decode_speed(model, tok)
    return entry


def token_stats(tok: Any) -> dict[str, float]:
    corpus, _, _ = kaz_rag()
    kk = " ".join(str(c["text"]) for c in corpus[:50]).split()[:1000]
    ru = " ".join(r["flores_passage"] for r in belebele("rus_Cyrl")[:30]).split()[:1000]

    def count(s: str) -> int:
        return len(tok(s, add_special_tokens=False)["input_ids"])

    return {"kk": k2.tokens_per_100_words(count, kk), "ru": k2.tokens_per_100_words(count, ru)}


def save_dequantized(model: Any, out: Path) -> None:
    """Write the dequantized weights as plain tensors. save_pretrained() re-quantizes an FP8 checkpoint on the way out
    (1 byte per weight plus weight_scale_inv), which bitsandbytes then reads as bf16: garbage (K2f2)."""
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if "weight_scale_inv" not in k}
    if any(v.dtype.itemsize < 2 for v in weights.values() if v.is_floating_point()):
        raise ValueError("the reference still holds 8-bit weights: not a dequantized model")
    if model.config.tie_word_embeddings if hasattr(model.config, "tie_word_embeddings") else False:
        weights.pop("lm_head.weight", None)
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
    cfg = copy.deepcopy(model.config)
    for obj in (cfg, getattr(cfg, "text_config", None)):
        if obj is not None and hasattr(obj, "quantization_config"):
            delattr(obj, "quantization_config")
    cfg.save_pretrained(out)


def load_sharded(mid: str, rev: str, dtype: Any) -> Any:
    from transformers import AutoModelForImageTextToText

    kw: dict[str, Any] = {"revision": rev, "cache_dir": CACHE, "dtype": dtype, "device_map": "balanced"}
    try:
        return AutoModelForCausalLM.from_pretrained(mid, **kw)
    except (ValueError, KeyError):  # multimodal checkpoints, as in load_base
        return AutoModelForImageTextToText.from_pretrained(mid, **kw)


def quantized(mid: str, rev: str | None, cfg: Any, dtype: Any) -> Any:
    from transformers import AutoModelForImageTextToText

    kw: dict[str, Any] = {"revision": rev, "cache_dir": CACHE, "quantization_config": cfg, "device_map": {"": 0}, "dtype": dtype}
    try:
        return AutoModelForCausalLM.from_pretrained(mid, **kw).eval()
    except (ValueError, KeyError):
        return AutoModelForImageTextToText.from_pretrained(mid, **kw).eval()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--sharded", nargs="*", default=[], help="models whose fp16 reference is loaded across both GPUs; int8/nf4 copies still load on GPU 0")
    ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--quants", nargs="*", default=["int8", "nf4"], choices=("int8", "nf4"))
    ap.add_argument("--skip-fp16-eval", action="store_true", help="the fp16 results exist already (another run): load the reference for the KL only")
    ap.add_argument("--free-ref", action="store_true", help="free the fp16 reference before loading the quantized copy")
    ap.add_argument("--dequantized-dir", type=Path, help="save the dequantized reference here and quantize from it (FP8 checkpoints refuse a bitsandbytes config)")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"), help="bfloat16 for checkpoints that dequantize to bf16 (Ministral FP8); float32 only for a CPU smoke test")
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--kazmmlu-n", type=int, default=1000)
    ap.add_argument("--n-gen", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    by_id = {c.model_id: c for c in CANDIDATES}
    dtype = getattr(torch, args.dtype)
    res: dict[str, Any] = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__,
                           "args": {k: str(v) for k, v in vars(args).items()}, "models": {}}  # fmt: skip

    def save() -> None:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1))

    for mid in args.models:
        c = by_id[mid]
        entry: dict[str, Any] = {"revision": c.revision, "tier": c.ladder_step, "license": c.license}
        res["models"][mid] = entry
        t_model, model = time.time(), None
        try:
            tok = AutoTokenizer.from_pretrained(mid, revision=c.revision, cache_dir=CACHE)
            entry["tokens_per_100_words"] = token_stats(tok)
            model = load_sharded(mid, c.revision, dtype) if mid in args.sharded else load_base(mid, c.revision, dtype)
            model.eval()
            entry["params"] = sum(p.numel() for p in model.parameters())
            entry["fp16_gb"] = entry["params"] * 2 / 1e9
            if not torch.isfinite(model(input_ids=tok("Hello", return_tensors="pt")["input_ids"].to(model_device(model))).logits).all():
                raise FloatingPointError("non-finite logits in fp16")
            entry["config_dims"] = config_dims(model)
            if not args.skip_fp16_eval:
                entry["fp16"] = evaluate(model, tok, args, full=True)
                print(mid, "fp16", {k: round(entry["fp16"]["belebele"][k]["decision"]["acc"], 3) for k in ("ru", "kk")},
                      "gen", entry["fp16"]["generation"]["pass_all"], flush=True)  # fmt: skip
            save()
            if not args.no_quant:
                from transformers import BitsAndBytesConfig

                texts = general_texts(40)
                ref_lp = ref_logprobs(model, tok, texts)
                src, src_rev = mid, c.revision
                if args.dequantized_dir:
                    save_dequantized(model, args.dequantized_dir)
                    src, src_rev = str(args.dequantized_dir), None
                if args.free_ref:
                    model = None
                    free()
                nf4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
                for name, cfg in (("int8", BitsAndBytesConfig(load_in_8bit=True)), ("nf4", nf4)):
                    if name not in args.quants:
                        continue
                    try:
                        qm = quantized(src, src_rev, cfg, dtype)
                        q = evaluate(qm, tok, args, full=name == "nf4")
                        q |= {"weights_gb": qm.get_memory_footprint() / 1e9, **kl_vs_cache(ref_lp, qm, tok, texts)}
                        entry[name] = q
                        print(mid, name, {k: round(q["belebele"][k]["decision"]["acc"], 3) for k in ("ru", "kk")}, f"KL {q['mean_kl']:.4f}", flush=True)
                    except Exception as e:  # noqa: BLE001 - a quantization that does not run is a result, not a crash
                        entry[name] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
                        print(mid, name, "FAILED", entry[name]["error"], flush=True)
                    qm = None  # noqa: F841
                    free()
                    save()
        except Exception as e:  # noqa: BLE001 - a model that does not run is a result, not a crash
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["trace"] = traceback.format_exc()[-1500:]
            print(mid, "FAILED", entry["error"], flush=True)
        entry["wall_s"] = round(time.time() - t_model, 1)
        model = None
        free()
        save()


if __name__ == "__main__":
    main()
