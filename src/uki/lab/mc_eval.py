"""Multiple-choice scoring by option log-likelihood (Belebele-style, no generation, no judge model).

The prefix is encoded once; each option is scored as a continuation on a copy of the KV cache.
acc: argmax of summed log-prob; acc_norm: argmax of log-prob per UTF-8 byte of the option.
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass
from typing import Any

import torch

from uki.lab.device import model_device

TEMPLATE = "Passage: {passage}\nQuestion: {question}\nAnswer:"


@dataclass(frozen=True)
class McItem:
    prefix: str
    options: tuple[str, ...]
    correct: int


def belebele_items(rows: list[dict[str, Any]]) -> list[McItem]:
    return [
        McItem(
            prefix=TEMPLATE.format(passage=r["flores_passage"], question=r["question"]),
            options=tuple(r[f"mc_answer{i}"] for i in range(1, 5)),
            correct=int(r["correct_answer_num"]) - 1,
        )
        for r in rows
    ]


def _cache_arg(model: Any) -> str:
    """The forward's KV-cache argument: `cache` from transformers 5.x (`past_key_values` is deprecated there and
    scheduled for removal), `past_key_values` before. A PEFT wrapper is looked through to its base model."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return "cache" if "cache" in inspect.signature(base.forward).parameters else "past_key_values"


def _cache_of(out: Any) -> Any:
    return out["cache"] if "cache" in out else out.past_key_values  # noqa: SIM401 - .get() would read the old name eagerly


@torch.inference_mode()
def option_logprobs(model: Any, tok: Any, item: McItem) -> list[float]:
    dev = model_device(model)
    prefix_ids = tok(item.prefix, return_tensors="pt", add_special_tokens=True)["input_ids"].to(dev)
    arg = _cache_arg(model)
    out = model(input_ids=prefix_ids, use_cache=True)
    last_logits = out.logits[0, -1].float()
    scores = []
    for opt in item.options:
        ids = tok(" " + opt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        cont = model(input_ids=ids, use_cache=True, **{arg: copy.deepcopy(_cache_of(out))})
        logits = torch.cat([last_logits[None], cont.logits[0, :-1].float()], dim=0)
        logp = torch.log_softmax(logits, dim=-1).gather(1, ids[0][:, None]).sum().item()
        scores.append(float(logp))
    return scores


def score_items(model: Any, tok: Any, items: list[McItem]) -> dict[str, Any]:
    hits = hits_norm = 0
    per_item = []
    for it in items:
        lp = option_logprobs(model, tok, it)
        norm = [s / max(len(o.encode("utf-8")), 1) for s, o in zip(lp, it.options, strict=True)]
        k = range(len(it.options))  # any number of options, not only Belebele's four
        a, b = int(max(k, key=lambda i: lp[i])), int(max(k, key=lambda i: norm[i]))
        hits += a == it.correct
        hits_norm += b == it.correct
        per_item.append([a == it.correct, b == it.correct])
    n = len(items)
    if n == 0:
        raise ValueError("no multiple-choice items to score")
    return {
        "n": n,
        "acc": hits / n,
        "acc_norm": hits_norm / n,
        "hits": hits,
        "hits_norm": hits_norm,
        "per_item": per_item,
    }
