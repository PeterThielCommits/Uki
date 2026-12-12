"""Kazakh typed on a Russian keyboard (ADR-0033): langid evidence and the BM25 query variant. Synthetic sentences only."""

from __future__ import annotations

import pytest

from uki.lang.kk_keyboard import _RU_COLLISIONS, KEYBOARD_WORDS, keyboard_hits
from uki.lang.langid import _RU_CYR_WORDS, detect_one
from uki.rag.index import QueryConfig, build_match


@pytest.mark.parametrize(
    "text",
    ["Мен бугин мектепке барамын", "Сабак ертен болады ма?", "Ертен сабак кашан болады?", "Достарымыздын уйине бардык"],
)
def test_keyboard_kazakh_is_kk(text: str) -> None:
    assert not any(c in "әғқңөұүһі" for c in text)
    r = detect_one(text)
    assert (r.primary, r.script) == ("kk", "cyrl")


@pytest.mark.parametrize(
    "text", ["Где ты сейчас", "Привет, как дела", "Да, я дома", "Еды нет дома", "Бары закрыты", "Мы пошли в кино"]
)
def test_short_russian_stays_ru(text: str) -> None:
    assert detect_one(text).primary == "ru"


def test_keyboard_words_do_not_overlap_russian_function_words() -> None:
    assert not KEYBOARD_WORDS & _RU_CYR_WORDS
    assert not KEYBOARD_WORDS & _RU_COLLISIONS


def test_both_i_spellings_are_listed() -> None:
    assert {"бугын", "бугин", "мектеп", "ертен"} <= KEYBOARD_WORDS  # бүгін with і as ы and as и


def test_endings_need_a_long_word() -> None:
    assert keyboard_hits(["достарымыздын"]) == 1  # genitive -дың typed as -дын
    assert keyboard_hits(["мыз"]) == 0  # an ending alone is not a word
    assert keyboard_hits(["другой", "хэштеги"]) == 0  # Russian words the ending list was checked against


def test_query_adds_i_variant_for_keyboard_kazakh() -> None:
    q = "Бугин мектепте сынып жиналысы болады ма?"
    m = build_match(q)
    assert m is not None and '"синип"*' in m and '"сынып"*' in m  # і as ы folds to the index's и; the original stays
    plain = build_match(q, QueryConfig(kk_morph=False))
    assert plain is not None and "синип" not in plain


def test_russian_query_gets_no_i_variant() -> None:
    q = "Сколько стоят билеты в музей?"
    assert build_match(q) == build_match(q, QueryConfig(kk_morph=False))
