"""Statistics for A/B and probes (Appendix E)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError("k must satisfy 0 <= k <= n")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def cluster_bootstrap_ci(
    wins_by_respondent: Mapping[str, Sequence[float]], B: int = 20_000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float]:
    """Two-stage bootstrap (respondents, then pairs within respondent) for the Tuned win share."""
    arrays = [np.asarray(v, dtype=float) for v in wins_by_respondent.values()]
    if not arrays or any(len(a) == 0 for a in arrays):
        raise ValueError("cluster_bootstrap_ci: empty respondent list or empty respondent")
    rng = np.random.default_rng(seed)
    stats = np.empty(B)
    for b in range(B):
        picked = rng.integers(0, len(arrays), len(arrays))
        wins = total = 0.0
        for i in picked:
            arr = arrays[i]
            wins += float(arr[rng.integers(0, len(arr), len(arr))].sum())
            total += len(arr)
        stats[b] = wins / total
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def rule_of_three(n: int) -> float:
    """95% upper bound on event probability after 0 events in n independent trials."""
    if n <= 0:
        raise ValueError("n must be positive")
    return 3.0 / n


def paired_bootstrap(a: Sequence[float], b: Sequence[float], seed: int, n_boot: int = 10_000) -> dict[str, object]:
    """Mean per-item difference a - b with a percentile 95% interval; items (queries) resampled with replacement."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and of equal length")
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
