"""Data for the "before / after" screen (TZ Stage 3): base vs personal model on the user's own prompts.

For each hold-out prompt the screen shows the base model's answer, the answer with tonight's adapter, and how close
each is to the way the user writes. Closeness is a measured number, not a slogan: cosine similarity of character
3-gram profiles (case-folded, whitespace-normalised) between an answer and the user's own hold-out replies, which the
model never trained on. Character n-grams work for Russian, Kazakh and mixed text without a tokenizer.

Everything stays on the device. Any answer in which the detector finds PII of a secret class is dropped (the card is
not shown); other PII types are masked. Aggregates are counts and means only.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uki.pii.detect import SECRET_TYPES, detect_spans

_WS = re.compile(r"\s+")
MASK = "[скрыто]"


def profile(texts: Sequence[str], n: int = 3) -> Counter[str]:
    grams: Counter[str] = Counter()
    for t in texts:
        s = f" {_WS.sub(' ', t.lower()).strip()} "
        grams.update(s[i : i + n] for i in range(max(0, len(s) - n + 1)))
    return grams


def cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    return dot / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))


def _safe(text: str) -> str | None:
    spans = detect_spans(text)
    if any(s.type in SECRET_TYPES for s in spans):
        return None
    for s in sorted(spans, key=lambda s: s.start, reverse=True):
        text = text[: s.start] + MASK + text[s.end :]
    return text


@dataclass(frozen=True)
class Card:
    prompt: str
    base: str
    tuned: str
    style_base: float
    style_tuned: float

    @property
    def style_delta(self) -> float:
        return self.style_tuned - self.style_base


@dataclass(frozen=True)
class Summary:
    cards: int
    dropped_pii: int
    tuned_closer: int  # cards where the personal answer is closer to the user's style
    mean_delta: float | None
    ci95: tuple[float, float] | None  # bootstrap over cards
    distinct_base: int = 0  # different answers among the cards: one stock phrase for every prompt = collapse
    distinct_tuned: int = 0


def build_cards(prompts: Sequence[str], user_replies: Sequence[str], base: Callable[[str], str],
                tuned: Callable[[str], str]) -> tuple[tuple[Card, ...], int]:  # fmt: skip
    """Cards for the screen plus the number dropped for secret-class PII. `user_replies` = hold-out targets."""
    if not user_replies:
        raise ValueError("need the user's own hold-out replies to measure style")
    ref = profile(user_replies)
    cards, dropped = [], 0
    for p in prompts:
        b, t, q = _safe(base(p)), _safe(tuned(p)), _safe(p)
        if b is None or t is None or q is None:
            dropped += 1
            continue
        cards.append(Card(q, b, t, round(cosine(profile([b]), ref), 6), round(cosine(profile([t]), ref), 6)))
    return tuple(cards), dropped


def summarize(cards: Sequence[Card], dropped: int, seed: int = 42, n_boot: int = 2000) -> Summary:
    if not cards:
        return Summary(0, dropped, 0, None, None)
    deltas = [c.style_delta for c in cards]
    rng = random.Random(seed)  # noqa: S311 - bootstrap, not security
    boots = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(n_boot))
    ci = (round(boots[int(0.025 * n_boot)], 6), round(boots[int(0.975 * n_boot) - 1], 6))
    return Summary(len(cards), dropped, sum(d > 0 for d in deltas), round(sum(deltas) / len(deltas), 6), ci,
                   len({c.base for c in cards}), len({c.tuned for c in cards}))  # fmt: skip
