"""uki.lab.kk_eval: normalisation of the four native Kazakh MC layouts, dedup, stratified draws, chance, Wilson."""

from __future__ import annotations

import math

import pytest

from uki.lab.kk_eval import (
    KkItem,
    chance,
    dedup,
    ent_items,
    kazmmlu_items,
    passage_items,
    qkey,
    stratified,
    texts_for_barrier,
    unique,
    wilson,
)


def _ent(q: str = "Абай қай жылы туған?", key: str = "B", **opts: str) -> dict[str, object]:
    row: dict[str, object] = {"subject": "kazakh", "question": q, "correct_answer": key}
    base = {"A": "1840", "B": "1845", "C": "1850", "D": "1855", "E": "1860", "F": "None", "G": "None", "H": "None"}
    row.update(base | opts)
    return row


def test_ent_drops_none_options_and_maps_the_key() -> None:
    (it,) = ent_items([_ent()], subject="kazakh_and_literature")
    assert it.options == ("1840", "1845", "1850", "1855", "1860")
    assert it.correct == 1 and it.subject == "kazakh_and_literature" and it.set == "ent"
    assert it.prefix == "Сұрақ: Абай қай жылы туған?\nЖауап:"


def test_ent_key_after_a_gap_still_points_at_its_option() -> None:
    (it,) = ent_items([_ent(key="E", C="None")])
    assert it.options[it.correct] == "1860" and len(it.options) == 4


@pytest.mark.parametrize(
    "row",
    [
        _ent(key="F"),  # the key names an empty option
        _ent(q="  "),  # no question
        _ent(B="1840"),  # two options are the same text: the right one shares its likelihood with a wrong one
        _ent(B="None", C="None", D="None", E="None"),  # one option left
    ],
)
def test_ent_unscorable_items_are_dropped(row: dict[str, object]) -> None:
    assert ent_items([row]) == []


def test_passage_items_carry_the_text_in_a_kazakh_frame() -> None:
    row = {"Text": "Мәтін бөлігі.", "Question": "Не?", "Correct Answer": "C", "Option A": "а", "Option B": "ә",
           "Option C": "б", "Option D": "в"}  # fmt: skip
    (it,) = passage_items("constitution", [row])
    assert it.correct == 2 and it.prefix == "Мәтін: Мәтін бөлігі.\nСұрақ: Не?\nЖауап:"


def test_kazmmlu_keeps_kazakh_rows_and_nan_options_are_empty() -> None:
    rows = [
        {"Subject": "Math", "Question": "2+2?", "Option A": "3", "Option B": "4", "Option C": "5", "Option D": "6",
         "Option E": math.nan, "Answer Key": "B", "Language": "Kazakh"},
        {"Subject": "Math", "Question": "2+3?", "Option A": "5", "Option B": "6", "Option C": "7", "Option D": "8",
         "Option E": math.nan, "Answer Key": "A", "Language": "Russian"},
    ]  # fmt: skip
    (it,) = kazmmlu_items(rows)
    assert it.options == ("3", "4", "5", "6") and it.correct == 1


def _it(q: str, subject: str = "s", n_opt: int = 4) -> KkItem:
    return KkItem("ent", subject, q, tuple(str(i) for i in range(n_opt)), 0)


def test_qkey_ignores_case_punctuation_and_spacing() -> None:
    assert qkey(_it("Абай қай жылы туған?")) == qkey(_it("абай  қай жылы туған"))


def test_dedup_removes_cross_set_and_internal_repeats() -> None:
    primary = [_it("бір сұрақ")]
    other = [_it("Бір сұрақ!"), _it("екі сұрақ"), _it("екі  сұрақ")]
    kept, dropped = dedup(primary, other)
    assert [i.question for i in kept] == ["екі сұрақ"] and dropped == 2
    assert len(unique(other)) == 2


def test_stratified_is_even_deterministic_and_capped() -> None:
    items = [_it(f"a{i}", "A") for i in range(50)] + [_it(f"b{i}", "B") for i in range(5)]
    d = stratified(items, 20, 42)
    assert len(d) == 20 and sum(i.subject == "B" for i in d) == 5  # B runs out, A fills the rest
    assert d == stratified(items, 20, 42) and d != stratified(items, 20, 7)
    assert len(stratified(items, 999, 1)) == 55 and len({i.question for i in stratified(items, 999, 1)}) == 55


def test_chance_follows_the_number_of_options() -> None:
    assert chance([_it("x", n_opt=4), _it("y", n_opt=5)]) == pytest.approx((0.25 + 0.2) / 2)


def test_wilson_matches_known_values_and_rejects_empty() -> None:
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo0, _ = wilson(0, 10)
    assert lo0 == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_barrier_text_joins_context_question_and_options() -> None:
    it = KkItem("dastur", "dastur", "Тыйым деген не?", ("құрал", "той"), 0, "Тыйым — тәрбие.")
    assert list(texts_for_barrier([it])) == ["Тыйым — тәрбие. Тыйым деген не? құрал той"]
