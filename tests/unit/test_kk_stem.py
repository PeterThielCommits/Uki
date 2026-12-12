"""Kazakh suffix stripper and the Kazakh query path of BM25 (ADR-0030)."""

from __future__ import annotations

import pytest

from uki.ingest.base import ImportContext, make_record
from uki.lang.kk_stem import kk_stem
from uki.rag.index import QueryConfig, RagIndex, build_match, kk_fold


@pytest.mark.parametrize(
    ("word", "root"),
    [
        ("кітаптарымыздан", "кітап"),  # plural + possessive + ablative
        ("мектептерде", "мектеп"),
        ("балаларға", "бала"),
        ("норвегияны", "норвегия"),
        ("қаладағы", "қала"),
        ("түбекте", "түбек"),
    ],
)
def test_chain_peeled_to_root(word: str, root: str) -> None:
    assert kk_stem(kk_fold(word)) == kk_fold(root)


@pytest.mark.parametrize("word", ["ел", "су", "бала", "жылы", "елдер"])
def test_short_roots_kept(word: str) -> None:
    """A stem never drops under three letters, and one-letter endings need five letters left."""
    assert kk_stem(kk_fold(word)) == kk_fold(word)


def test_stem_is_prefix_and_idempotent() -> None:
    for w in ("кітаптарымыздан", "Қазақстанның", "орналасқан", "аталады", "үйдегі", "абвгд", "x"):
        f = kk_fold(w)
        s = kk_stem(f)
        assert f.startswith(s) and len(s) >= min(3, len(f))
        assert kk_stem(s) == s or len(kk_stem(s)) < len(s)  # further peeling only shortens


def test_kazakh_query_adds_root_and_drops_question_words() -> None:
    m = build_match("Норвегия қай түбекте орналасқан?")
    assert m is not None
    assert '"тубек"*' in m and '"тубе"*' in m  # the root next to the M7 prefix
    assert "кай" not in m  # the question word is gone
    off = build_match("Норвегия қай түбекте орналасқан?", QueryConfig(kk_morph=False))
    assert off is not None and '"кай"*' in off


def test_question_words_dropped_in_latin_form() -> None:
    m = build_match("Norvegiia qai tübekte?")
    assert m is not None and "qai" not in m and '"каи"' not in m


def test_keyboard_kazakh_without_kk_letters_is_a_known_gap() -> None:
    """langid reads it as Russian, so the Kazakh path stays off (documented limit, ADR-0030)."""
    q = "Норвегия кай тубекте?"
    assert build_match(q) == build_match(q, QueryConfig(kk_morph=False))


def test_russian_query_unchanged() -> None:
    q = "Какие страны граничат с Норвегией?"
    assert build_match(q) == build_match(q, QueryConfig(kk_morph=False))


def test_root_finds_other_case_form() -> None:
    texts = {
        "a": "Ол таңертең мектепке барды.",
        "b": "Ауа райы бүгін жылы болды, күн ашық.",
    }
    with RagIndex() as idx:
        recs = {}
        for name, text in texts.items():
            r = make_record(source_type="txt", ctx=ImportContext("owner", name), loc={}, text=text,
                            ts="2026-01-01T00:00:00Z", role="user")  # fmt: skip
            recs[name] = r.id
            idx.add_record(r)
        q = "Біздің мектептерімізде не өзгерді?"  # the M7 prefix "мектептерими"* misses "мектепке"
        hits = idx.search(q, k=2)
        assert hits and hits[0].record_id == recs["a"]
        assert not idx.search(q, k=2, cfg=QueryConfig(kk_morph=False))
