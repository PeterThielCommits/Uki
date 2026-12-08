"""Exact + near-duplicate detection (MinHash over character shingles; deterministic)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

_NUM_PERM = 64
_MERSENNE = (1 << 61) - 1
_rng = np.random.default_rng(20240607)  # fixed constants -> deterministic signatures
_A = _rng.integers(1, _MERSENNE, size=_NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, _MERSENNE, size=_NUM_PERM, dtype=np.uint64)


def _shingles(text: str, k: int = 4) -> set[int]:
    t = re.sub(r"\W+", " ", text.lower()).strip()
    grams = {t[i : i + k] for i in range(max(1, len(t) - k + 1))}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") & 0xFFFFFFFF for g in grams}


def _signature(text: str) -> np.ndarray:
    sh = np.fromiter(_shingles(text), dtype=np.uint64)
    if sh.size == 0:
        return np.zeros(_NUM_PERM, dtype=np.uint64)
    return ((np.outer(sh, _A) + _B) % np.uint64(_MERSENNE)).min(axis=0)


def near_duplicates(texts: Sequence[str], threshold: float = 0.85) -> set[int]:
    """Indices of later items that duplicate an earlier one (estimated Jaccard >= threshold)."""
    sigs = [_signature(t) for t in texts]
    seen: list[int] = []
    drop: set[int] = set()
    for i, s in enumerate(sigs):
        if any(float(np.mean(s == sigs[j])) >= threshold for j in seen):
            drop.add(i)
        else:
            seen.append(i)
    return drop
