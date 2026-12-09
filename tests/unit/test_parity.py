"""U5: parity metrics between two backends (5.4). Eval C22."""

import math

import numpy as np
import pytest

from uki.eval.parity import ParityThresholds, parity, passes, per_position, summarize


def test_identical_logits() -> None:
    x = np.random.default_rng(0).standard_normal((5, 7, 11))
    s = parity(x, x)
    assert s.mean_kl == pytest.approx(0.0, abs=1e-12) and s.top1_agreement == 1.0 and s.n_positions == 35


def test_shift_invariance() -> None:
    x = np.random.default_rng(1).standard_normal((3, 9))
    assert parity(x, x + 5.0).mean_kl == pytest.approx(0.0, abs=1e-12)


def test_golden_two_class_kl() -> None:
    a = np.log(np.array([[0.75, 0.25]]))
    b = np.log(np.array([[0.5, 0.5]]))
    expected = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
    s = parity(a, b)
    assert s.mean_kl == pytest.approx(expected, rel=1e-12)
    assert s.top1_agreement == 1.0  # tie in b resolves to index 0 == argmax(a)

def test_top1_disagreement_counted() -> None:
    a = np.array([[2.0, 0.0], [0.0, 2.0]])
    b = np.array([[2.0, 0.0], [2.0, 0.0]])
    assert parity(a, b).top1_agreement == 0.5


def test_extreme_logits_are_stable() -> None:
    a = np.array([[1e4, -1e4, 0.0]])
    s = parity(a, a * 0.999)
    assert np.isfinite(s.mean_kl) and np.isfinite(s.p95_kl)


def test_mask_excludes_positions() -> None:
    a = np.array([[[2.0, 0.0], [0.0, 2.0]]])
    b = np.array([[[2.0, 0.0], [2.0, 0.0]]])
    s = parity(a, b, mask=np.array([[True, False]]))
    assert s.n_positions == 1 and s.top1_agreement == 1.0


def test_shape_mismatch_and_empty() -> None:
    with pytest.raises(ValueError):
        parity(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        parity(np.zeros((2, 3)), np.zeros((2, 3)), mask=np.zeros(2, dtype=bool))


def test_passes_threshold() -> None:
    x = np.random.default_rng(2).standard_normal((4, 6))
    th = ParityThresholds(max_mean_kl=0.01, min_top1=0.95)
    assert passes(parity(x, x), th)
    assert not passes(parity(x, -x), th)


def test_batched_summary_equals_whole() -> None:
    g = np.random.default_rng(3)
    a, b = g.standard_normal((6, 4, 9)), g.standard_normal((6, 4, 9))
    parts = [per_position(a[i : i + 2], b[i : i + 2]) for i in range(0, 6, 2)]
    pooled = summarize(np.concatenate([k for k, _ in parts]), np.concatenate([t for _, t in parts]))
    assert pooled == parity(a, b)
    with pytest.raises(ValueError):
        summarize(np.array([]), np.array([], dtype=bool))
