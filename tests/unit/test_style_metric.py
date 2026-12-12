"""ADR-0030: style closeness that ignores the topic, and the leave-one-out test that it separates authors."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from uki.eval.style_metric import (
    FUNCTION_WORDS,
    HABITS,
    StyleModel,
    distort,
    gap_closed,
    habit_profile,
    habit_shift,
    length_ratio,
    loo_auc,
    owner_words,
    paired_summary,
    raw_closeness,
)

# Two synthetic authors who write about the same two subjects. Everything here is invented.
TOPIC_1 = "карта маршрут вокзал билет поезд перрон касса вагон проводник расписание пересадка станция тупик".split()  # noqa: SIM905
TOPIC_2 = "борщ сметана свёкла укроп кастрюля бульон капуста морковь черпак плита рецепт соль перец".split()  # noqa: SIM905
COMMON = "и в на что это не как но то так же уже ещё только очень потом тогда если когда".split()  # noqa: SIM905


def author_a(rng: random.Random, topic: list[str]) -> str:  # short, lowercase, exclamations
    out = []
    for _ in range(rng.randint(2, 4)):
        words = [rng.choice(("короче", "типа", "кстати")) if rng.random() < 0.5 else rng.choice(COMMON)]
        words += [rng.choice(topic) if rng.random() < 0.5 else rng.choice(COMMON) for _ in range(rng.randint(2, 4))]
        out.append(" ".join(words) + rng.choice(("!", "!!", " ))")))
    return "\n".join(out)


def author_b(rng: random.Random, topic: list[str]) -> str:  # long, formal, commas, periods
    out = []
    for _ in range(rng.randint(2, 3)):
        words = [rng.choice(("Таким образом,", "Следовательно,", "Безусловно,"))]
        words += [rng.choice(topic) if rng.random() < 0.5 else rng.choice(COMMON) for _ in range(rng.randint(9, 13))]
        words.insert(rng.randint(4, 8), ",")
        out.append(" ".join(words).replace(" ,", ",") + ".")
    return " ".join(out).capitalize()


def texts(author, topic: list[str], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [author(rng, topic) for _ in range(n)]


def test_distortion_masks_topic_words_keeps_function_words_shape_and_case() -> None:
    keep = frozenset({"и", "короче"})
    assert distort("Короче, борщ и 42 Вагона!", keep) == "Короче, xxxx и ## Xxxxxx!"
    assert distort("a  b\t c\nd", frozenset()) == "l l l\nl"  # blanks collapse, the line break stays
    assert distort("API-ключ Docker", frozenset()) == "LLL-xxxx Llllll"  # the script of a word is a habit: Latin vs Cyrillic
    assert distort("Всё же ЕЩЁ борщ", FUNCTION_WORDS) == "Всё же ЕЩЁ xxxx"  # ё / е and case do not matter for the lookup
    assert all(w not in FUNCTION_WORDS for w in TOPIC_1 + TOPIC_2)  # no subject word is ever kept


def test_owner_words_need_two_texts_and_ignore_a_word_repeated_in_one() -> None:
    owner = ["борщ борщ борщ борщ и", "поезд и в", "карта и в", "вокзал и в"]
    assert owner_words(owner, 3) == frozenset({"и", "в"})  # "борщ" x4 lives in one text only: topic, not habit
    assert owner_words(["борщ борщ и"], 3) == frozenset({"борщ", "и"})  # under 4 texts one is enough
    assert StyleModel.build(owner).keep == FUNCTION_WORDS  # the owner's own words are off by default
    assert "борщ" in StyleModel.build(["борщ и", "борщ в"], owner_k=2).keep


def test_the_metric_tells_two_authors_apart_even_on_the_same_topic_in_both_directions() -> None:
    for seed in range(1, 6):  # every seed, not a lucky one
        a, b = texts(author_a, TOPIC_1, 12, seed), texts(author_b, TOPIC_1, 12, seed + 50)
        assert loo_auc(a, b, n_boot=200)["auc"] >= 0.9, seed  # short habits vs long foreign text
        assert loo_auc(b, a, n_boot=200)["auc"] >= 0.9, seed


def test_a_short_author_is_not_lost_to_long_foreign_text_unlike_the_raw_cosine() -> None:
    """Regression for the first design (cosine of 3-gram counts): the owner's own short texts scored below long foreign
    ones because a short profile is noisy. Leave-one-out AUC was 0.25 on this very setup."""
    a, b = texts(author_a, TOPIC_1, 12, 1), texts(author_b, TOPIC_1, 12, 51)
    assert statistics.fmean(len(t) for t in b) > 2 * statistics.fmean(len(t) for t in a)
    assert loo_auc(a, b, n_boot=200)["auc"] >= 0.9
    assert loo_auc(a, b, score=raw_closeness, n_boot=200)["auc"] < 0.7  # the metric it replaces


def test_topic_does_not_buy_closeness_but_it_does_in_the_raw_metric() -> None:
    """Reference: author A on subject 1. Candidates: A on subject 2 (right habits, wrong subject) against B on subject 1
    (wrong habits, right subject). The style model prefers the first; the raw metric prefers the second."""
    ref_texts = texts(author_a, TOPIC_1, 14, 3)
    ref = StyleModel.build(ref_texts)
    a_other_topic, b_same_topic = texts(author_a, TOPIC_2, 20, 4), texts(author_b, TOPIC_1, 20, 5)
    pairs = list(zip(a_other_topic, b_same_topic, strict=True))
    wins = sum(ref.closeness(x) > ref.closeness(y) for x, y in pairs)
    raw_wins = sum(raw_closeness(x, ref_texts) > raw_closeness(y, ref_texts) for x, y in pairs)
    assert wins >= 16  # >= 80 % of pairs
    assert raw_wins <= 8  # the topic-mixed metric is fooled by the subject in most pairs


def test_loo_auc_of_identical_populations_is_chance() -> None:
    pool = texts(author_a, TOPIC_1, 40, 6)
    r = loo_auc(pool[:20], pool[20:], n_boot=200)
    assert 0.3 < r["auc"] < 0.7  # the same author on both sides: nothing to tell apart


def test_closeness_is_a_negative_bits_per_character_and_blank_is_a_uniform_guess() -> None:
    m = StyleModel.build(texts(author_a, TOPIC_1, 10, 8))
    own, foreign = texts(author_a, TOPIC_2, 30, 9), texts(author_b, TOPIC_2, 30, 9)
    assert all(m.closeness(t) <= 0 for t in own + foreign)  # a probability never exceeds 1
    assert statistics.fmean(map(m.closeness, own)) > statistics.fmean(map(m.closeness, foreign))  # on average, not per pair
    assert m.closeness("") == m.closeness("   ") == -math.log2(m.vocab)


def test_loo_auc_accepts_the_raw_scorer_and_refuses_too_little_data() -> None:
    a, b = texts(author_a, TOPIC_1, 8, 7), texts(author_b, TOPIC_1, 8, 8)
    assert 0 <= loo_auc(a, b, score=raw_closeness, n_boot=50)["auc"] <= 1
    with pytest.raises(ValueError):
        loo_auc(a[:2], b)
    with pytest.raises(ValueError):
        loo_auc(a, [])
    with pytest.raises(ValueError):
        StyleModel.build([])


def test_paired_summary_counts_resamples_conversations_and_validates() -> None:
    base, tuned = [0.2, 0.3, 0.4, 0.5], [0.3, 0.3, 0.6, 0.4]
    r = paired_summary(base, tuned, clusters=["c1", "c1", "c2", "c2"])
    assert r["n"] == 4 and r["clusters"] == 2 and r["tuned_better"] == 2 and r["base_better"] == 1
    assert r["mean_delta"] == pytest.approx(0.05) and r["ci_lo"] <= r["mean_delta"] <= r["ci_hi"]
    assert paired_summary(base, tuned) == paired_summary(base, tuned)  # seeded
    nll = paired_summary(base, tuned, clusters=["c1", "c1", "c2", "c2"], higher_is_better=False)  # lower is better
    assert nll["tuned_better"] == 1 and nll["base_better"] == 2 and nll["mean_delta"] == r["mean_delta"]
    with pytest.raises(ValueError):
        paired_summary([0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        paired_summary([], [])


def test_gap_closed_and_length_ratio() -> None:
    assert gap_closed([0.2, 0.2], [0.3, 0.3], [0.4, 0.4]) == pytest.approx(0.5)
    assert gap_closed([0.2], [0.3], [0.1]) is None  # the owner is not closer than the base: nothing to close
    assert length_ratio(["a" * 100, "a" * 300], ["b" * 50]) == pytest.approx(4.0)
    assert statistics.fmean([length_ratio(["x"], ["y"])]) == 1.0


def test_habit_profile_reads_known_features_off_a_text() -> None:
    p = habit_profile(["Привет, мир! Смотри https://x.example/a 12\n- один\n- два\n**жирный** текст."])
    assert set(p) == set(HABITS)
    assert p["urls_per_1000ch"] > 0 and p["digits_per_100ch"] > 0 and p["exclamations_per_100ch"] > 0
    assert p["markdown_bold_per_1000ch"] > 0 and p["list_line_share"] == pytest.approx(2 / 4) and p["ends_with_period"] == 1.0
    assert 0 < p["latin_share"] < 0.5 and p["emoji_per_100ch"] == 0
    with pytest.raises(ValueError):
        habit_profile(["", "  "])


def test_habit_shift_reports_movement_only_where_owner_and_base_differ() -> None:
    owner = ["ссылка https://a.example/1 цена 100", "ещё https://b.example/2 цена 200"]  # url + digits, no bold
    base = ["**Важно**: вот **список**\n- пункт\n- пункт", "**Итог**: всё **хорошо**\n- да\n- нет"]
    tuned_toward = ["вот https://c.example/3 цена 300", "и https://d.example/4 цена 400"]
    rows = {r["habit"]: r for r in habit_shift(owner, base, tuned_toward)}
    assert rows["urls_per_1000ch"]["material"] and rows["urls_per_1000ch"]["closed"] > 0.5
    assert rows["markdown_bold_per_1000ch"]["closed"] > 0.9  # bold gone, the owner writes none
    away = {r["habit"]: r for r in habit_shift(owner, base, base)}  # tuned == base: no move at all
    assert all(r["closed"] == 0 for r in away.values())
    assert not rows["emoji_per_100ch"]["material"] and rows["emoji_per_100ch"]["closed"] == 0.0  # nothing to move toward
