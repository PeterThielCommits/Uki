"""Review 3: parity KL follows rel_entr semantics, so masked (-inf) logits do not turn the KL into NaN."""

from __future__ import annotations

import math
import warnings

import numpy as np

from uki.eval.parity import ParityThresholds, parity, passes

NEG = -np.inf


def test_identical_logits_with_a_masked_token_have_zero_kl() -> None:
    a = np.array([[[2.0, 1.0, NEG, 0.5]]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "invalid value" RuntimeWarning either
        s = parity(a, a.copy())
    assert s.mean_kl == 0.0 and s.max_kl == 0.0
    assert passes(s, ParityThresholds(max_mean_kl=0.01, min_top1=0.9))


def test_token_masked_only_in_p_contributes_nothing() -> None:
    a = np.array([[2.0, 1.0, NEG, 0.5]])
    b = np.array([[2.0, 1.0, 0.3, 0.5]])
    pa = np.exp(a[0] - np.logaddexp.reduce(a[0]))
    pb = np.exp(b[0] - np.logaddexp.reduce(b[0]))
    keep = pa > 0
    expect = float(np.sum(pa[keep] * np.log(pa[keep] / pb[keep])))
    s = parity(a, b)
    assert math.isfinite(s.mean_kl) and math.isclose(s.mean_kl, expect, rel_tol=1e-9)


def test_token_possible_in_p_but_masked_in_q_is_infinite_kl_and_fails() -> None:
    a = np.array([[2.0, 1.0, 0.3, 0.5]])
    b = np.array([[2.0, 1.0, NEG, 0.5]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = parity(a, b)
    assert s.mean_kl == s.p95_kl == s.max_kl == math.inf and not passes(
        s, ParityThresholds(max_mean_kl=1e9, min_top1=0.0)
    )
