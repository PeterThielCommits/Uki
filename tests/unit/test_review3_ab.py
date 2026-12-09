"""Review 3: the Gate 1 respondent minimum is fixed by the PREREG (n >= 10 after exclusions), not a config knob."""

from __future__ import annotations

import pytest

from uki.eval.ab import GATE1_MIN_RESPONDENTS, ABConfig, analyze, build_session


def _items(n: int) -> list[dict[str, str]]:
    return [{"prompt_id": f"p{i}", "kind": "style", "lang": "ru", "tuned": f"T{i}", "base": f"B{i}"} for i in range(n)]


def test_min_respondents_is_the_prereg_constant() -> None:
    assert GATE1_MIN_RESPONDENTS == 10
    assert ABConfig().min_respondents == GATE1_MIN_RESPONDENTS


@pytest.mark.parametrize("n", [-1, 0, 1, 9])
def test_config_cannot_lower_the_respondent_minimum(n: int) -> None:
    with pytest.raises(ValueError, match="min_respondents"):
        ABConfig(min_respondents=n)


def test_one_perfect_respondent_never_passes_gate1() -> None:
    cfg = ABConfig(bootstrap=200)
    s = build_session("r1", _items(30), cfg)
    resp = {p.pair_id: (p.expected_side if p.attention else ("left" if p.left_is_tuned else "right")) for p in s.pairs}
    a = analyze({"r1": s}, {"r1": resp}, cfg)
    assert a.point == 1.0 and a.n_respondents == 1 and a.decision == "FAIL" and a.underpowered


def test_a_stricter_minimum_is_still_allowed() -> None:
    assert ABConfig(min_respondents=15).min_respondents == 15
