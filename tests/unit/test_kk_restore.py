"""Kazakh letter restoration (ADR-0034). Synthetic texts only."""

from __future__ import annotations

import numpy as np
import pytest

from uki.lang.kk_restore import KkRestorer
from uki.rag.hybrid import dense_query

CORPUS = [
    "Біз мектепке бардық. Мектептегі сабақтар қызық болды.",
    "Үзінді бойынша қайсысы дұрыс? Үзіндіде көп мәлімет бар.",
    "Қазақстанның астанасы — Астана. Қаланың көшелері кең.",
    "Балалар кітапханаға барды, кітаптарды оқыды.",
]


@pytest.fixture(scope="module")
def r() -> KkRestorer:
    return KkRestorer.from_texts(CORPUS)


def test_dictionary_restores_both_i_spellings(r: KkRestorer) -> None:
    assert r.restore("кайсысы дурыс") == "қайсысы дұрыс"
    assert r.restore("узиндиде") == r.restore("узындыде") == "үзіндіде"


def test_char_model_restores_a_form_the_corpus_never_saw(r: KkRestorer) -> None:
    assert "үзіндіге" not in " ".join(CORPUS)
    assert r.restore_word("узиндиге") == "үзіндіге"  # root from the corpus, ending by vowel harmony


def test_correct_kazakh_and_case_are_kept(r: KkRestorer) -> None:
    assert r.restore("Мектепте қызық болды!") == "Мектепте қызық болды!"
    assert r.restore("Казакстаннын астанасы") == "Қазақстанның астанасы"


def test_seed_words_work_on_an_empty_corpus() -> None:
    assert KkRestorer.from_texts([]).restore("рахмет, жаксы") == "рахмет, жақсы"


def test_russian_texts_are_not_learned() -> None:
    r = KkRestorer.from_texts(["Привет, как дела? Всё хорошо, спасибо."])
    assert "привет" not in r.words


def test_translit_mode_keeps_read_letters_and_resolves_i_y(r: KkRestorer) -> None:
    assert r.restore("қаисысы", translit=True) == "қайсысы"
    assert r.restore("қаисысы") == "қаисысы"  # keyboard mode leaves words that already have Kazakh letters


def test_order_is_validated() -> None:
    with pytest.raises(ValueError):
        KkRestorer.from_texts(CORPUS, order=1)


def test_deterministic() -> None:
    a, b = KkRestorer.from_texts(CORPUS), KkRestorer.from_texts(list(reversed(CORPUS)))
    assert a.words == b.words and a.restore("кашан узиндиге") == b.restore("кашан узиндиге")


def test_dense_query_uses_the_restorer_for_keyboard_kazakh(r: KkRestorer) -> None:
    q = "Узинди бойынша кайсысы дурыс болады?"
    assert dense_query(q) == q
    assert dense_query(q, r) == "Үзінді бойынша қайсысы дұрыс болады?"


def test_dense_query_restores_translit_kazakh(r: KkRestorer) -> None:
    assert "қайсысы" in dense_query("uzindi boiynsha qaisysy durys bolady?", r)


def test_dense_query_leaves_russian_and_correct_kazakh(r: KkRestorer) -> None:
    for q in ("Какой ответ правильный по отрывку?", "Үзінді бойынша қайсысы дұрыс?"):
        assert dense_query(q, r) == q


def test_hybrid_passes_the_restorer(r: KkRestorer, tmp_path) -> None:  # noqa: ANN001
    from uki.rag.hybrid import DenseIndex, HybridRetriever
    from uki.rag.index import RagIndex

    seen: list[str] = []

    class Emb:
        dim = 2

        def embed(self, texts, kind):  # noqa: ANN001, ANN202, ARG002
            seen.extend(texts)
            return np.ones((len(texts), 2), np.float32)

    with RagIndex(str(tmp_path / "i.sqlite")) as lex:
        HybridRetriever(lex, DenseIndex(2), Emb(), restorer=r).search("кайсысы дурыс болады?")
    assert seen == ["қайсысы дұрыс болады?"]


def test_corpus_gate_finds_formal_kazakh_and_skips_russian(r: KkRestorer) -> None:
    assert r.looks_kazakh("Узиндиде кайсысы дурыс?")
    assert not r.looks_kazakh("Какой ответ правильный?")
    assert not r.looks_kazakh("мектепте")  # one word is not enough evidence


def test_dense_query_tells_i_from_short_i_in_latin_2021(r: KkRestorer) -> None:
    assert dense_query("Qaisysy dūrys?") == "Қаисысы дұрыс?"  # without the restorer: и for й
    assert dense_query("Qaisysy dūrys?", r) == "Қайсысы дұрыс?"


def test_bench_is_registered_and_explicit() -> None:
    from uki import cli

    assert (cli.ROOT / "benchmarks" / cli.SUITES["kk-restore"]).is_file()
    assert "kk-restore" not in cli.ALL  # downloads Kaz-RAG
