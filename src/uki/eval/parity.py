"""Backend parity (5.4): KL(p_a || p_b) per position and top-1 agreement between two backends' logits.

Thresholds are [PROPOSAL] until fixed by ADR-0011 from measured quantisation spread.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ParityStats:
    mean_kl: float
    p95_kl: float
    max_kl: float
    top1_agreement: float
    n_positions: int


@dataclass(frozen=True)
class ParityThresholds:
    max_mean_kl: float
    min_top1: float


def _log_softmax(x: NDArray[np.float64]) -> NDArray[np.float64]:
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return np.asarray(z - np.log(np.exp(z).sum(axis=-1, keepdims=True)), dtype=np.float64)


def per_position(
    a: NDArray[np.floating], b: NDArray[np.floating], mask: NDArray[np.bool_] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """KL(p_a || p_b) and top-1 agreement for every scored position (for batched aggregation)."""
    if a.shape != b.shape or a.ndim < 2:
        raise ValueError("logit shapes must match and include a vocab axis")
    la = _log_softmax(np.asarray(a, dtype=np.float64)).reshape(-1, a.shape[-1])
    lb = _log_softmax(np.asarray(b, dtype=np.float64)).reshape(-1, a.shape[-1])
    keep = np.ones(la.shape[0], dtype=bool) if mask is None else np.asarray(mask, dtype=bool).reshape(-1)
    if keep.shape[0] != la.shape[0] or not keep.any():
        raise ValueError("mask must match positions and select at least one")
    la, lb = la[keep], lb[keep]
    pa = np.exp(la)
    with np.errstate(invalid="ignore"):  # -inf - -inf: a token masked in both backends
        terms = np.where(pa > 0, pa * (la - lb), 0.0)  # rel_entr: 0 where p = 0, +inf where only q = 0
    kl = np.maximum(terms.sum(axis=-1), 0.0)
    return kl, la.argmax(-1) == lb.argmax(-1)


def summarize(kl: NDArray[np.float64], agree: NDArray[np.bool_]) -> ParityStats:
    if kl.size == 0 or kl.shape != agree.shape:
        raise ValueError("need matching, non-empty per-position arrays")
    with np.errstate(invalid="ignore"):  # inf - inf while interpolating between two infinite KLs
        p95 = float(np.quantile(kl, 0.95))
    if math.isnan(p95) and not np.isnan(kl).any():
        p95 = math.inf  # interpolation between infinite KLs; the quantile itself is +inf
    return ParityStats(float(kl.mean()), p95, float(kl.max()), float(agree.mean()), int(kl.size))


def parity(a: NDArray[np.floating], b: NDArray[np.floating], mask: NDArray[np.bool_] | None = None) -> ParityStats:
    """a, b: (..., vocab) logits from the two backends on identical inputs; mask: (...) positions to score."""
    return summarize(*per_position(a, b, mask))


def passes(s: ParityStats, th: ParityThresholds) -> bool:
    return s.mean_kl <= th.max_mean_kl and s.top1_agreement >= th.min_top1
