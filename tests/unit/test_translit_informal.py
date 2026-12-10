"""Informal Latin (keyboard translit, no Kazakh letters) -> Cyrillic, for query expansion in RAG.

Hand-written words, not Belebele questions (the M7 queries are not used to design the rules)."""

import pytest

from uki.lang.translit import informal_latn_to_cyrl
from uki.rag.index import build_match


@pytest.mark.parametrize(
    ("lat", "cyr"),
    [
        ("shkola", "школа"), ("chelovek", "человек"), ("zhizn", "жизн"), ("khorosho", "хорошо"),
        ("shchuka", "щука"), ("tsirk", "цирк"), ("yabloko", "яблоко"), ("yug", "юг"),
        ("novyy", "новый"), ("sinyaya", "синяя"), ("kitaptardy", "китаптарды"), ("qazaq", "қазақ"),
        ("jaqsy", "жақсы"), ("Shymkent", "Шымкент"),
    ],
)  # fmt: skip
def test_informal_latin_to_cyrillic(lat: str, cyr: str) -> None:
    assert informal_latn_to_cyrl(lat) == cyr


def test_non_latin_and_digits_pass_through() -> None:
    assert informal_latn_to_cyrl("2026 года") == "2026 года"


def test_rag_query_expands_keyboard_translit() -> None:
    m = build_match("shkola")
    assert m is not None and '"школ"*' in m


def test_rag_query_still_expands_2021_latin() -> None:
    m = build_match("qazaqstan")
    assert m is not None and '"казакс"*' in m
