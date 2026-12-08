import pytest

from uki.eval.stats import cluster_bootstrap_ci, rule_of_three, wilson


def test_wilson_reference_values() -> None:
    lo, hi = wilson(140, 200)
    assert lo == pytest.approx(0.6330, abs=1e-3)
    assert hi == pytest.approx(0.7590, abs=1e-3)


def test_wilson_edges() -> None:
    assert wilson(0, 10)[0] == pytest.approx(0.0)
    assert wilson(10, 10)[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        wilson(1, 0)


def test_rule_of_three() -> None:
    assert rule_of_three(500) == pytest.approx(0.006)
    with pytest.raises(ValueError):
        rule_of_three(0)


def test_cluster_bootstrap_wider_than_wilson_when_clustered() -> None:
    # 10 respondents: half always prefer Tuned, half never -> strong clustering
    wins = {f"r{i}": [1] * 20 if i < 7 else [0] * 20 for i in range(10)}
    lo, hi = cluster_bootstrap_ci(wins, B=4000, seed=42)
    wlo, whi = wilson(140, 200)
    assert lo < wlo and hi > whi


def test_cluster_bootstrap_deterministic() -> None:
    wins = {f"r{i}": [1, 0, 1, 1] for i in range(5)}
    assert cluster_bootstrap_ci(wins, B=500, seed=1) == cluster_bootstrap_ci(wins, B=500, seed=1)
