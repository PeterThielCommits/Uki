"""Kazakh suffix stripper and the Kazakh query path of BM25 (ADR-0031)."""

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


def test_keyboard_kazakh_without_kk_letters_takes_the_kazakh_path() -> None:
    """Closed gap of ADR-0031: langid now reads Russian-keyboard Kazakh as kk (ADR-0033), so roots are added."""
    q = "Ертен мектепте сабак болады ма?"
    m = build_match(q)
    assert m is not None and m != build_match(q, QueryConfig(kk_morph=False)) and '"бол"*' in m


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


def _m8() -> object:
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415

    from uki import cli  # noqa: PLC0415

    path = cli.ROOT / "benchmarks" / cli.SUITES["kz-rag"]
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("m8_kz_rag", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kz_rag_suite_is_registered_and_explicit() -> None:
    from uki import cli  # noqa: PLC0415

    assert (cli.ROOT / "benchmarks" / cli.SUITES["kz-rag"]).is_file()
    assert "kz-rag" not in cli.ALL  # downloads data and, with dense arms, an embedder


def test_kz_rag_bench_scoring_helpers() -> None:
    pytest.importorskip("huggingface_hub")  # the bench loads its data through the lab extra
    m8 = _m8()
    assert m8._ndcg(0) == 1.0 and m8._ndcg(1) == pytest.approx(1 / 1.584962500721156)  # type: ignore[attr-defined]
    assert m8._ndcg(None) == 0.0  # type: ignore[attr-defined]
