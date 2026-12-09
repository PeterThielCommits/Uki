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
    t = re.sub(r"\W+", " ", text.lower()).strip() or text  # emoji/punctuation-only: shingle the raw text
    grams = {t[i : i + k] for i in range(max(1, len(t) - k + 1))}
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") & 0xFFFFFFFF for g in grams}


def _signature(text: str) -> np.ndarray:
    sh = np.fromiter(_shingles(text), dtype=np.uint64)
    if sh.size == 0:
        return np.zeros(_NUM_PERM, dtype=np.uint64)
    return ((np.outer(sh, _A) + _B) % np.uint64(_MERSENNE)).min(axis=0)


_BANDS, _ROWS = 16, 4  # 16 x 4 = _NUM_PERM; <= 15 mismatching rows always leave one whole band equal
_LSH_EXACT_ABOVE = 1 - _BANDS / _NUM_PERM  # 0.75: above it banding finds every pair the full scan would


def _matches(sig: np.ndarray, others: np.ndarray, threshold: float) -> bool:
    return bool(others.size) and bool(((others == sig).mean(axis=1) >= threshold).any())


def near_duplicates(texts: Sequence[str], threshold: float = 0.85) -> set[int]:
    """Indices of later items that duplicate an earlier kept one (estimated Jaccard >= threshold).

    Same result as comparing every item with every kept item; candidates come from LSH banding when that is
    exact (threshold > 0.75), otherwise from one vectorized comparison against all kept signatures."""
    sigs = np.stack([_signature(t) for t in texts]) if texts else np.zeros((0, _NUM_PERM), dtype=np.uint64)
    kept: list[int] = []
    bands: list[dict[bytes, list[int]]] = [{} for _ in range(_BANDS)]
    drop: set[int] = set()
    for i, s in enumerate(sigs):
        keys = [s[b * _ROWS : (b + 1) * _ROWS].tobytes() for b in range(_BANDS)]
        if threshold > _LSH_EXACT_ABOVE:
            cand = sorted({j for b, k in enumerate(keys) for j in bands[b].get(k, ())})
        else:
            cand = kept
        if _matches(s, sigs[cand], threshold):
            drop.add(i)
            continue
        kept.append(i)
        for b, k in enumerate(keys):
            bands[b].setdefault(k, []).append(i)
    return drop
