"""K2 analysis: result JSON(s) of k2_base_fit.py -> markdown tables and the G-kk decision by the PREREG rule (uki.eval.k2).

Usage: python benchmarks/k2_report.py k2_a.json [k2_b.json ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from uki.eval import k2


def ci(b: dict[str, Any]) -> str:
    lo, hi = b["decision"]["ci95"]
    return f"{b['decision']['acc']:.3f} [{lo:.3f}; {hi:.3f}] {b['decision']['format']}"


def cell(x: dict[str, Any] | None, *path: str) -> str:
    for p in path:
        if not isinstance(x, dict) or p not in x:
            return "—"
        x = x[p]
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def merge_entry(old: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    """Runs of the same model complement each other (a re-run after an out-of-memory, a quantization-only run).
    A failure never overwrites an existing key; a later success replaces an earlier one."""
    if old is None:
        return dict(new)
    out = dict(old)
    for k, v in new.items():
        failed = k in ("error", "trace") or (isinstance(v, dict) and "error" in v)
        if not (failed and k in out):
            out[k] = v
    if any("belebele" in (out.get(q) or {}) for q in ("fp16", "nf4")):
        out.pop("error", None)
        out.pop("trace", None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    models: dict[str, dict[str, Any]] = {}
    for f in ap.parse_args().files:
        for mid, new in json.loads(f.read_text())["models"].items():
            models[mid] = merge_entry(models.get(mid), new)
    print(
        "| модель | ступень | параметры | Belebele ru F1 / F2 (fp16) | Belebele kk F1 / F2 (fp16) | токенов/100 слов kk · ru | tok/s T4 |"
    )
    print("|---|---|---|---|---|---|---|")
    for mid, e in models.items():
        fp = e.get("fp16")
        if not fp:
            print(f"| {mid} | {e.get('tier', '—')} | — | не запустилась: {e.get('error', '?')} | | | |")
            continue
        be = fp["belebele"]
        t = e.get("tokens_per_100_words", {})
        print(f"| {mid} | {e['tier']} | {e['params'] / 1e9:.2f} млрд | {be['ru']['F1']['acc_norm']:.3f} / {be['ru']['F2']['acc']:.3f} | "
              f"{be['kk']['F1']['acc_norm']:.3f} / {be['kk']['F2']['acc']:.3f} | {t.get('kk', 0):.0f} · {t.get('ru', 0):.0f} | {fp.get('decode_tok_s', 0):.1f} |")  # fmt: skip
    print(
        "\n| модель | вес | Belebele kk (решающая, 95 % ДИ) | KazMMLU kk (ДИ) · шанс | KazMMLU ru | годных генераций | nf4−fp16 нижняя гр. | KL nf4 | влезает (ОЗУ, ГБ) | G-kk |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    summary: dict[str, dict[str, Any]] = {}
    for mid, e in models.items():
        for q in ("fp16", "int8", "nf4"):
            r = e.get(q)
            if not r or "belebele" not in r:
                continue
            c = k2.entry_conditions(e) if q == "nf4" else None
            mm = r.get("kazmmlu", {})
            kk_m, ru_m = mm.get("kk"), mm.get("ru")
            kk_cell = (
                f"{kk_m['acc']:.3f} [{kk_m['ci95'][0]:.3f}; {kk_m['ci95'][1]:.3f}] · {kk_m['chance']:.3f}"
                if kk_m
                else "—"
            )
            ru_cell = f"{ru_m['acc']:.3f}" if ru_m else "—"
            gen = f"{r['generation']['pass_all']:.2f}" if "generation" in r else "—"
            dl = f"{c['inputs']['quant_diff_lo']:+.3f}" if c and "inputs" in c else "—"
            fits = c["fit"]["fits_train_in"] if c and c.get("fit") else "—"
            verdict = ("✅" if c["g_kk"] else "❌") if c else ""
            print(f"| {mid} {q} | {r.get('weights_gb', e.get('fp16_gb', 0)):.2f} ГБ | {ci(r['belebele']['kk'])} | {kk_cell} | {ru_cell} | {gen} | {dl} | "
                  f"{cell(r, 'mean_kl')} | {fits} | {verdict} |")  # fmt: skip
            if c and q == "nf4":
                summary[mid] = {
                    "tier": e["tier"],
                    "g_kk": c["g_kk"],
                    "kazmmlu_kk": kk_m["acc"] if kk_m else 0.0,
                    "conditions": c,
                }
    print("\nУсловия G-kk (nf4):")
    for mid, s in summary.items():
        c = s["conditions"]
        print(f"- {mid}: " + ", ".join(f"{k}={'да' if c[k] else 'нет'}" for k in ("belebele_kk", "kazmmlu_kk", "generation", "quantization", "fits")) + f" → {'G-kk' if s['g_kk'] else 'не годна'}")  # fmt: skip
    top3 = sorted(summary, key=lambda m: -summary[m]["kazmmlu_kk"])[:3]
    print("\nШорт-лист по KazMMLU-kk (nf4):", top3)
    print("Рекомендация по ступеням:", k2.recommend(summary))


if __name__ == "__main__":
    main()
