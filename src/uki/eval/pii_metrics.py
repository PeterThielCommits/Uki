"""Span-level PII metrics. `leak_recall`: gold value fully covered by any detected span (what matters
for privacy); `typed_recall`: covered by a span of the same type; precision over all predictions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from uki.eval.stats import wilson
from uki.pii.detect import detect_spans
from uki.synth.pii_corpus import Item


def evaluate(items: Iterable[Item]) -> dict[str, Any]:
    cells: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0, 0])  # n, leak_hit, typed_hit
    pred_total = pred_correct = neg_items = neg_fp_items = 0
    for it in items:
        spans = detect_spans(it.text, known_names=it.known_names)
        pred_total += len(spans)
        if it.subset == "negative":
            neg_items += 1
            neg_fp_items += bool(spans)
        for g in it.gold:
            cell = cells[(it.subset, it.lang, g.type)]
            cell[0] += 1
            covering = [s for s in spans if s.start <= g.start and s.end >= g.end]
            cell[1] += bool(covering)
            cell[2] += any(s.type == g.type for s in covering)
        pred_correct += sum(any(s.start < g.end and g.start < s.end for g in it.gold) for s in spans)
    out: dict[str, Any] = {"cells": {}}
    for (subset, lang, ptype), (n, leak, typed) in sorted(cells.items()):
        lo, _ = wilson(leak, n)
        out["cells"][f"{subset}/{lang}/{ptype}"] = {
            "n": n, "leak_recall": round(leak / n, 5), "leak_recall_ci95_low": round(lo, 5), "typed_recall": round(typed / n, 5)
        }  # fmt: skip
    out["precision"] = round(pred_correct / max(pred_total, 1), 5)
    out["negative_fp_item_rate"] = round(neg_fp_items / max(neg_items, 1), 5)
    out["negative_items"] = neg_items
    return out


def aggregate(cells: dict[str, Any], subset: str) -> dict[str, dict[str, float]]:
    by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for key, v in cells.items():
        sub, _, ptype = key.split("/")
        if sub == subset:
            by_type[ptype][0] += v["n"]
            by_type[ptype][1] += round(v["leak_recall"] * v["n"])
    res = {}
    for ptype, (n, hit) in sorted(by_type.items()):
        lo, _ = wilson(hit, n)
        res[ptype] = {"n": n, "leak_recall": round(hit / n, 5), "ci95_low": round(lo, 5)}
    return res
