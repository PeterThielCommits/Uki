"""K2 helpers (docs/ml/REPORTS/K2-PREREG.md): few-shot prompts, generation checks, the G-kk decision rule and the memory fit.

Pure Python (no torch): the GPU script `benchmarks/k2_base_fit.py` only runs models; every rule that decides something lives here
and is unit-tested. Nothing here reads a result before the rule is fixed: thresholds are the constants below, copied from the PREREG.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from uki.dataset.knowledge import grounded_score
from uki.devices.ladder import GB, OVERHEAD_GB, ModelStep, train_memory_gb
from uki.eval.stats import paired_bootstrap, wilson

T = TypeVar("T")

LETTERS = "ABCDE"
N_SHOT = 5
# G-kk thresholds (PREREG section 4)
BELEBELE_KK_LO = 0.50
KAZMMLU_OVER_CHANCE = 0.15
GEN_PASS_MIN = 0.70
QUANT_DROP_LO = -0.03
BOOT = 4000
RAM_CLASSES_GB = (4, 6, 8, 12)
BUDGET_FRAC = 0.5  # [HYPOTHESIS]: the app may use half of the device RAM
CYR_SHARE_MIN = 0.95
FOREIGN_RUN = 20
REPEAT_MAX = 0.20
GROUNDED_MIN = 0.8
GEN_MAX_NEW = 512

_CYR = re.compile(r"[\u0400-\u04FF]")
_FOREIGN = re.compile(rf"[A-Za-z\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]{{{FOREIGN_RUN},}}")
_Q_KEYS = ("сұрақ", "q", "question", "вопрос")
_A_KEYS = ("жауап", "a", "answer", "ответ")


def pick(items: Sequence[T], n: int, seed: int = 42) -> list[T]:
    """Deterministic subsample keeping the original order."""
    if n >= len(items):
        return list(items)
    idx = sorted(random.Random(seed).sample(range(len(items)), n))  # noqa: S311 - sampling, not crypto
    return [items[i] for i in idx]


# --- Belebele few-shot (the dataset has no dev split: shots are taken from the set itself, never from the item's own passage) ---


def belebele_shot_sets(rows: Sequence[Mapping[str, Any]], k: int = N_SHOT) -> tuple[list[int], list[int]]:
    """Two disjoint-by-passage sets of k exemplar indices: A from the first questions, B from the next ones."""
    a: list[int] = []
    seen: set[str] = set()
    for i, r in enumerate(rows):
        if r["flores_passage"] not in seen:
            a.append(i)
            seen.add(r["flores_passage"])
        if len(a) == k:
            break
    b: list[int] = []
    for i, r in enumerate(rows):
        if r["flores_passage"] not in seen:
            b.append(i)
            seen.add(r["flores_passage"])
        if len(b) == k:
            break
    if len(a) < k or len(b) < k:
        raise ValueError("not enough distinct passages for two few-shot sets")
    return a, b


def belebele_block(row: Mapping[str, Any], answer: str | None = None) -> str:
    opts = "".join(f"{LETTERS[i]}. {row[f'mc_answer{i + 1}']}\n" for i in range(4))
    tail = f" {answer}\n\n" if answer else ""
    return f"Passage: {row['flores_passage']}\nQuestion: {row['question']}\n{opts}Answer:{tail}"


BELEBELE_HEADER = "Read the passage and answer the multiple-choice question with the letter of the correct option.\n\n"


def belebele_f2(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], list[tuple[str, str, int]]]:
    """({'A': prefix, 'B': prefix}, [(set key, item suffix, correct index)]): an item whose passage is among set A's uses set B."""
    a, b = belebele_shot_sets(rows)
    passages_a = {rows[i]["flores_passage"] for i in a}

    def prefix(idx: Sequence[int]) -> str:
        return BELEBELE_HEADER + "".join(
            belebele_block(rows[i], LETTERS[int(rows[i]["correct_answer_num"]) - 1]) for i in idx
        )

    prefixes = {"A": prefix(a), "B": prefix(b)}
    items = [
        ("B" if r["flores_passage"] in passages_a else "A", belebele_block(r), int(r["correct_answer_num"]) - 1)
        for r in rows
    ]
    return prefixes, items


# --- KazMMLU few-shot (dev.csv of the same subset) ---

MMLU_HEADER = "The following are multiple choice questions (with answers).\n\n"


def mmlu_options(row: Mapping[str, Any]) -> list[str]:
    return [
        str(row[f"Option {L}"]).strip() for L in LETTERS if str(row.get(f"Option {L}", "")).strip() not in ("", "nan")
    ]


def mmlu_block(row: Mapping[str, Any], answer: str | None = None) -> str:
    opts = "".join(f"{LETTERS[i]}. {o}\n" for i, o in enumerate(mmlu_options(row)))
    tail = f" {answer}\n\n" if answer else ""
    return f"{str(row['Question']).strip()}\n{opts}Answer:{tail}"


def mmlu_prompt(row: Mapping[str, Any], shots: Sequence[Mapping[str, Any]]) -> str:
    return MMLU_HEADER + "".join(mmlu_block(s, str(s["Answer Key"]).strip()) for s in shots[:N_SHOT]) + mmlu_block(row)


def mmlu_chance(rows: Sequence[Mapping[str, Any]]) -> float:
    """Mean of 1 / number of options: the expected accuracy of a random guesser on exactly these questions."""
    return sum(1 / len(mmlu_options(r)) for r in rows) / len(rows)


# --- decision metric ---


def best_format(f1: Mapping[str, Any], f2: Mapping[str, Any]) -> tuple[str, float, float, float]:
    """The better of F1 (acc_norm) and F2 (letter accuracy) by point estimate: (name, acc, lo, hi). Same rule for every model."""
    c1, c2 = f1["acc_norm"], f2["acc"]
    name, acc, hits = ("F1", c1, f1["hits_norm"]) if c1 >= c2 else ("F2", c2, f2["hits"])
    lo, hi = wilson(int(hits), int(f1["n"]))
    return name, acc, lo, hi


def paired_lower(a: Sequence[int], b: Sequence[int], seed: int = 42) -> float:
    """Lower end of the 95% paired-bootstrap interval of mean(a - b) over the same items."""
    return float(paired_bootstrap([float(x) for x in a], [float(x) for x in b], seed, BOOT)["ci95"][0])  # type: ignore[index]


# --- generation checks (necessary conditions, not quality) ---


def parse_cards(text: str) -> list[tuple[str, str]] | None:
    """Question/answer pairs from the model's JSON (code fences allowed); None if there is no valid list of cards."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    cards = []
    for d in data if isinstance(data, list) else []:
        if not isinstance(d, dict):
            return None
        low = {str(k).strip().lower(): v for k, v in d.items()}
        q = next((low[k] for k in _Q_KEYS if k in low), None)
        a = next((low[k] for k in _A_KEYS if k in low), None)
        if not isinstance(q, str) or not isinstance(a, str):
            return None
        cards.append((q.strip(), a.strip()))
    return cards


def cyrillic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(bool(_CYR.match(c)) for c in letters) / len(letters) if letters else 0.0


def repeat_share(text: str, n: int = 3) -> float:
    """Share of word n-grams that repeat an earlier one."""
    w = re.findall(r"\w+", text.lower())
    grams = [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def gen_checks(text: str, source: str, finished: bool) -> dict[str, bool]:
    cards = parse_cards(text)
    ok_cards = (
        cards is not None
        and len(cards) >= 2
        and all(q and a for q, a in cards)
        and len({q.casefold() for q, _ in cards}) == len(cards)
    )
    values = " ".join(f"{q} {a}" for q, a in cards or [])
    return {
        "json": bool(ok_cards),
        "kazakh_script": bool(cards) and cyrillic_share(values) >= CYR_SHARE_MIN and not _FOREIGN.search(values),
        "grounded": bool(cards) and all(grounded_score(a, source) >= GROUNDED_MIN for _, a in cards or []),
        "no_repeats": repeat_share(text) < REPEAT_MAX,
        "finished": finished,
    }


def gen_summary(checks: Sequence[Mapping[str, bool]]) -> dict[str, Any]:
    n = len(checks)
    if n == 0:
        raise ValueError("no generations")
    by = {k: sum(c[k] for c in checks) / n for k in checks[0]}
    return {"n": n, "pass_all": sum(all(c.values()) for c in checks) / n, "by_check": by}


def tokens_per_100_words(count: Callable[[str], int], words: Sequence[str]) -> float:
    if not words:
        raise ValueError("no words")
    return count(" ".join(words)) / len(words) * 100


# --- memory fit by formula (not a phone measurement, I-7) ---


def fit_row(
    cfg: Mapping[str, int], params: int, weights_gb: float, rank: int = 8, seq: int = 512, ctx: int = 2048
) -> dict[str, Any]:
    """Training and inference memory from the model's own config and its MEASURED quantized weights."""
    step = ModelStep("k2", float(params), cfg["layers"], cfg["hidden"], cfg["intermediate"], cfg["vocab"], cfg["heads"], cfg["kv_heads"],
                     cfg["head_dim"], rank)  # fmt: skip
    bits = weights_gb * GB * 8 / params
    train = train_memory_gb(step, seq, bits)
    kv = 2 * step.layers * ctx * step.kv_heads * step.head_dim * 2 / GB
    infer = weights_gb + OVERHEAD_GB + kv
    return {"train_gb": train, "infer_gb": infer, "fits_train_in": [r for r in RAM_CLASSES_GB if train <= BUDGET_FRAC * r],
            "fits_infer_in": [r for r in RAM_CLASSES_GB if infer <= BUDGET_FRAC * r]}  # fmt: skip


# --- the G-kk rule (PREREG section 4), evaluated on the nf4 weights ---


def g_kk(m: Mapping[str, Any]) -> dict[str, Any]:
    """`m`: belebele_kk_lo, kazmmlu_kk_lo, kazmmlu_chance, gen_pass, quant_diff_lo, fits_train_in. Missing value = condition not met."""

    def num(k: str) -> float | None:
        v = m.get(k)
        return float(v) if v is not None else None

    b, k, c, g, q = (num(x) for x in ("belebele_kk_lo", "kazmmlu_kk_lo", "kazmmlu_chance", "gen_pass", "quant_diff_lo"))
    cond = {
        "belebele_kk": b is not None and b >= BELEBELE_KK_LO,
        "kazmmlu_kk": k is not None and c is not None and k >= c + KAZMMLU_OVER_CHANCE,
        "generation": g is not None and g >= GEN_PASS_MIN,
        "quantization": q is not None and q >= QUANT_DROP_LO,
        "fits": bool(m.get("fits_train_in")),
    }
    return {**cond, "g_kk": all(cond.values())}


def recommend(models: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """Per tier: the G-kk model with the best KazMMLU-kk point estimate, else 'extractive only'. models: id -> {tier, g_kk, kazmmlu_kk}."""
    out: dict[str, str] = {}
    for tier in ("T1", "T2", "T3"):
        ok = [(v["kazmmlu_kk"], mid) for mid, v in models.items() if tier in str(v["tier"]) and v["g_kk"]]
        out[tier] = max(ok)[1] if ok else "extractive only"
    return out


def _hits(block: Mapping[str, Any], fmt: str) -> list[int]:
    return list(block["F1"]["per_item_norm"] if fmt == "F1" else block["F2"]["per_item"])


def entry_conditions(entry: Mapping[str, Any]) -> dict[str, Any]:
    """The five G-kk inputs from one model's result JSON, read from its nf4 run and paired with its own fp16 run.
    A model that did not run, or whose nf4 did not run, gets every missing input as None (so g_kk is False and the reason is visible)."""
    nf4, fp = entry.get("nf4") or {}, entry.get("fp16") or {}
    if "belebele" not in nf4 or "belebele" not in fp:
        return {"g_kk": False, "reason": entry.get("error") or (nf4.get("error") if nf4 else "no nf4 run"), **g_kk({})}
    kk = nf4["belebele"]["kk"]
    fmt = kk["decision"]["format"]
    diff_lo = paired_lower(_hits(kk, fmt), _hits(fp["belebele"]["kk"], fmt))
    dims = entry.get("config_dims")
    fits = fit_row(dims, entry["params"], nf4["weights_gb"]) if dims else None
    m = {
        "belebele_kk_lo": kk["decision"]["ci95"][0],
        "kazmmlu_kk_lo": nf4["kazmmlu"]["kk"]["ci95"][0],
        "kazmmlu_chance": nf4["kazmmlu"]["kk"]["chance"],
        "gen_pass": nf4["generation"]["pass_all"],
        "quant_diff_lo": diff_lo,
        "fits_train_in": fits["fits_train_in"] if fits else None,
    }
    return {**g_kk(m), "inputs": m, "fit": fits, "decision_format": fmt}
