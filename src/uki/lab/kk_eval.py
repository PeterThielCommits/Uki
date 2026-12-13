"""[LAB] Native Kazakh multiple-choice eval (ADR-0038): ENT, Constitution, Dastur, KazMMLU-kk. No torch.

Items are written by Kazakh speakers (exams, the Constitution, an encyclopedia of customs), not translated, which is
what Belebele-kk is. Loading normalises the four layouts into one `KkItem`; `dedup` drops a KazMMLU item whose question
is also an ENT question (both reuse exam banks such as itest.kz); `stratified` draws a fixed number per subject so a
small n never reads one subject. Scoring is by option log-likelihood (`uki.lab.mc_eval`), so chance differs per item
(4 or 5 options): `chance` is the mean of 1/len(options) over the drawn items, never a flat 0.25.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

LETTERS = "ABCDEFGH"
# a Kazakh template: the items are Kazakh, and an English frame ("Passage/Question/Answer") is one more foreign signal
TEMPLATE_CTX = "Мәтін: {text}\nСұрақ: {question}\nЖауап:"
TEMPLATE = "Сұрақ: {question}\nЖауап:"
_NONE = {"", "none", "nan"}


@dataclass(frozen=True)
class KkItem:
    set: str  # ent | constitution | dastur | kazmmlu
    subject: str
    question: str
    options: tuple[str, ...]
    correct: int
    context: str = ""

    @property
    def prefix(self) -> str:
        if self.context:
            return TEMPLATE_CTX.format(text=self.context.strip(), question=self.question.strip())
        return TEMPLATE.format(question=self.question.strip())


def _clean(x: Any) -> str:
    s = "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x).strip()
    return "" if s.lower() in _NONE else s


def _item(set_: str, subject: str, question: Any, opts: Sequence[Any], key: Any, context: Any = "") -> KkItem | None:
    """None when the item cannot be scored fairly: no question, < 2 options, a key outside the options, or two options
    that are the same text (the log-likelihood of the right one would be shared with a wrong one)."""
    letters = [(LETTERS[i], _clean(o)) for i, o in enumerate(opts)]
    kept = [(ltr, o) for ltr, o in letters if o]
    k = _clean(key).upper()[:1]
    q = _clean(question)
    texts = [o for _, o in kept]
    if not q or len(kept) < 2 or k not in {ltr for ltr, _ in kept} or len(set(map(_norm, texts))) != len(texts):
        return None
    correct = [ltr for ltr, _ in kept].index(k)
    return KkItem(set_, subject, q, tuple(texts), correct, _clean(context))


def ent_items(rows: Iterable[Mapping[str, Any]], subject: str | None = None) -> list[KkItem]:
    """`subject`: the exam file's name; the rows' own `subject` field merges exams (7 files, 4 labels)."""
    out = []
    for r in rows:
        subj = subject or str(r["subject"])
        it = _item("ent", subj, r["question"], [r.get(c) for c in LETTERS], r["correct_answer"])
        if it:
            out.append(it)
    return out


def passage_items(set_: str, rows: Iterable[Mapping[str, Any]]) -> list[KkItem]:
    """Constitution and Dastur: a passage, a question about it, four options."""
    out = []
    for r in rows:
        opts = [r.get(f"Option {c}") for c in "ABCD"]
        it = _item(set_, set_, r["Question"], opts, r["Correct Answer"], r.get("Text", ""))
        if it:
            out.append(it)
    return out


def kazmmlu_items(rows: Iterable[Mapping[str, Any]]) -> list[KkItem]:
    out = []
    for r in rows:
        if str(r.get("Language", "")) != "Kazakh":
            continue
        opts = [r.get(f"Option {c}") for c in "ABCDE"]
        it = _item("kazmmlu", str(r["Subject"]), r["Question"], opts, r["Answer Key"])
        if it:
            out.append(it)
    return out


def _norm(s: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", s.lower()))


def qkey(item: KkItem) -> str:
    return hashlib.blake2b(_norm(item.question).encode(), digest_size=10).hexdigest()


def dedup(primary: Sequence[KkItem], other: Sequence[KkItem]) -> tuple[list[KkItem], int]:
    """`other` without items whose normalised question is in `primary` or repeats inside `other`; and how many went."""
    seen = {qkey(i) for i in primary}
    out = []
    for it in other:
        k = qkey(it)
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out, len(other) - len(out)


def unique(items: Sequence[KkItem]) -> list[KkItem]:
    return dedup([], items)[0]


def stratified(items: Sequence[KkItem], n: int, seed: int) -> list[KkItem]:
    """n items, as even across subjects as the subjects allow; deterministic in (items, n, seed)."""
    by: dict[str, list[KkItem]] = {}
    for it in items:
        by.setdefault(it.subject, []).append(it)
    rng = random.Random(seed)  # noqa: S311 - sampling, not security
    pools = {s: rng.sample(v, len(v)) for s, v in sorted(by.items())}
    out: list[KkItem] = []
    while len(out) < min(n, len(items)):
        for s in sorted(pools):
            if pools[s] and len(out) < n:
                out.append(pools[s].pop())
    return out


def chance(items: Sequence[KkItem]) -> float:
    return sum(1 / len(i.options) for i in items) / len(items)


def wilson(hits: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        raise ValueError("wilson interval of zero items")
    p = hits / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def texts_for_barrier(items: Iterable[KkItem]) -> Iterable[str]:
    """Everything a corpus must not contain: question, context and every option joined (an option alone is too short)."""
    for it in items:
        yield f"{it.context} {it.question} {' '.join(it.options)}".strip()
