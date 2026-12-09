"""The LSH-banded near-dup search must return exactly what the brute-force pairwise scan returns."""

import random
import time

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.dataset.dedup import _signature, near_duplicates


def _brute(texts: list[str], threshold: float) -> set[int]:
    sigs = [_signature(t) for t in texts]
    seen: list[int] = []
    drop: set[int] = set()
    for i, s in enumerate(sigs):
        if any(float(np.mean(s == sigs[j])) >= threshold for j in seen):
            drop.add(i)
        else:
            seen.append(i)
    return drop


_WORDS = st.sampled_from(["мама", "мыла", "раму", "сәлем", "қалай", "ok", "😂", "!!", "да", "нет"])
_TEXT = st.lists(_WORDS, min_size=0, max_size=8).map(" ".join)
_BASE = st.lists(_TEXT, min_size=1, max_size=6)


@settings(max_examples=150, deadline=None)
@given(base=_BASE, picks=st.lists(st.integers(0, 5), max_size=30), edits=st.lists(_WORDS, max_size=30),
       threshold=st.sampled_from([0.5, 0.6, 0.7, 0.75, 0.76, 0.8, 0.85, 0.9, 1.0]))  # fmt: skip
def test_lsh_equals_brute_force(base: list[str], picks: list[int], edits: list[str], threshold: float) -> None:
    texts = list(base)
    for k, p in enumerate(picks):  # near-variants of earlier texts: append one word
        texts.append(f"{base[p % len(base)]} {edits[k]}" if k < len(edits) else base[p % len(base)])
    assert near_duplicates(texts, threshold) == _brute(texts, threshold)


def test_near_duplicates_is_subquadratic_in_practice() -> None:
    rng = random.Random(0)
    words = [f"слово{i}" for i in range(5000)]
    texts = [" ".join(rng.choice(words) for _ in range(8)) for _ in range(4000)]
    t = time.perf_counter()
    near_duplicates(texts)
    assert time.perf_counter() - t < 5.0  # brute force: ~21 s on the CI container
