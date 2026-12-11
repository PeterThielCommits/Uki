"""Before/after screen data: style closeness is measured, PII never reaches the screen."""

from __future__ import annotations

import pytest

from uki.eval.before_after import MASK, Card, build_cards, cosine, profile, summarize

USER = ["ок, щас гляну)) скинь плиз", "ааа понял, давай завтра)) я в шк до 3", "норм, ща скину))"]


def formal(_p: str) -> str:
    return "Здравствуйте. Благодарю за ваше сообщение. Я рассмотрю данный вопрос в ближайшее время."


def casual(_p: str) -> str:
    return "ок, щас скину)) давай завтра"


def test_profile_and_cosine_basics() -> None:
    a = profile(["абв абв"])
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, profile(["xyz"])) == 0.0
    assert cosine(profile([]), a) == 0.0
    assert profile(["  АБВ\n\tабв "]) == profile(["абв абв"])


def test_the_casual_answer_is_measured_closer_to_a_casual_user() -> None:
    cards, dropped = build_cards(["скинешь дз?", "го завтра?"], USER, formal, casual)
    assert dropped == 0 and len(cards) == 2
    assert all(c.style_tuned > c.style_base and c.style_delta > 0 for c in cards)
    s = summarize(cards, dropped)
    assert s.tuned_closer == 2 and s.mean_delta is not None and s.mean_delta > 0
    assert s.ci95 is not None and s.ci95[0] <= s.mean_delta <= s.ci95[1]


def test_no_effect_gives_a_zero_delta() -> None:
    cards, _ = build_cards(["a?", "b?"], USER, casual, casual)
    s = summarize(cards, 0)
    assert s.tuned_closer == 0 and s.mean_delta == 0.0 and s.ci95 == (0.0, 0.0)


def test_secret_in_any_answer_or_prompt_drops_the_card() -> None:
    leak = lambda _p: "пароль: qwerty12345"  # noqa: E731
    cards, dropped = build_cards(["вопрос", "пароль от почты: qwerty12345"], USER, casual, leak)
    assert cards == () and dropped == 2
    cards, dropped = build_cards(["пароль от почты: qwerty12345"], USER, casual, casual)
    assert cards == () and dropped == 1


def test_non_secret_pii_is_masked_not_shown() -> None:
    phone = lambda _p: "звони +7 701 234 56 78))"  # noqa: E731
    cards, _ = build_cards(["как связаться?"], USER, formal, phone)
    assert "701" not in cards[0].tuned and MASK in cards[0].tuned


def test_style_needs_the_users_own_replies() -> None:
    with pytest.raises(ValueError):
        build_cards(["x"], [], casual, casual)


def test_empty_summary() -> None:
    assert summarize((), 3).cards == 0 and summarize((), 3).dropped_pii == 3 and summarize((), 3).mean_delta is None


def test_card_delta() -> None:
    assert Card("p", "b", "t", 0.25, 0.5).style_delta == 0.25


def test_a_collapsed_adapter_is_visible_in_the_summary() -> None:
    """The same stock phrase for every prompt scores well on style but is not an answer: distinct counts expose it."""
    prompts = [f"вопрос {i}" for i in range(6)]
    cards, dropped = build_cards(prompts, USER, lambda p: f"ответ на {p}", lambda _p: "ок, щас скину))")
    s = summarize(cards, dropped, n_boot=50)
    assert (s.distinct_base, s.distinct_tuned) == (6, 1)
