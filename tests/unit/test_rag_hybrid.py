"""Hybrid RAG: RRF fusion, immutable dense index, persistence, deletion, retriever over the FTS5 index."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from uki.core.errors import UkiError
from uki.ingest.base import ImportContext, make_record
from uki.lang.langid import detect_one
from uki.lang.translit import cyrl_to_latn
from uki.rag.hybrid import DenseIndex, HybridRetriever, dense_query, rrf
from uki.rag.index import RagIndex, kk_fold


class Topics:
    """Toy embedder: one axis per topic keyword (so a paraphrase without shared stems still matches)."""

    dim = 4
    TOPICS = (("кітап", "книг", "библиотек", "оқу"), ("футбол", "доп", "матч"), ("тамақ", "еда", "суп"), ())

    def embed(self, texts: Sequence[str], kind: str) -> npt.NDArray[np.float32]:
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            for j, words in enumerate(self.TOPICS[:3]):
                out[i, j] = sum(w in low for w in words)
            out[i, 3] = 0.01 * (zlib.crc32(low.encode()) % 7)
        return out


def rec(text: str, i: int):  # noqa: ANN201
    return make_record(source_type="txt", ctx=ImportContext("owner", f"n{i}.txt"), loc={}, text=text,
                       ts="2026-01-01T00:00:00Z", role="user")  # fmt: skip


DOCS = ["Кітапханада жаңа кітаптар бар, оқу залы ашық.", "Вчера смотрели матч, футбол был отличный.",
        "Мама сварила суп, еда очень вкусная."]  # fmt: skip


def build(tmp: Path) -> tuple[RagIndex, DenseIndex]:
    lex = RagIndex(str(tmp / "rag.sqlite"))
    dense = DenseIndex(Topics.dim)
    emb = Topics()
    for i, t in enumerate(DOCS):
        r = rec(t, i)
        lex.add_record(r)
        chunks = lex.chunks_of(r.id)
        dense = dense.add([c.chunk_id for c in chunks], [c.record_id for c in chunks],
                          emb.embed([c.text for c in chunks], "passage"))  # fmt: skip
    return lex, dense


def test_rrf_rewards_agreement_and_is_deterministic() -> None:
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert [c for c, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert [c for c, _ in fused][2:] == ["c", "d"]
    assert rrf([["x", "x", "y"]]) == rrf([["x", "y"]])
    assert rrf([]) == []
    with pytest.raises(ValueError):
        rrf([["a"]], k=0)


def test_dense_index_is_immutable_and_deduplicates() -> None:
    d0 = DenseIndex(2)
    d1 = d0.add(["c1"], ["r1"], np.array([[3.0, 4.0]], np.float32))
    assert d0.ids == () and d1.ids == ("c1",)
    assert np.allclose(d1.vectors, [[0.6, 0.8]])
    assert d1.add(["c1"], ["r1"], np.array([[1.0, 0.0]], np.float32)) is d1
    d2 = d1.add(["c2"], ["r2"], np.array([[1.0, 0.0]], np.float32))
    assert d2.search(np.array([1.0, 0.1], np.float32), 1) == ["c2"]
    assert d2.delete_record("r2").ids == ("c1",) and d2.delete_record("r1").delete_record("r2").vectors is None
    assert DenseIndex(2).search(np.array([1.0, 0.0], np.float32), 3) == []


def test_dense_index_rejects_bad_shapes_and_nan() -> None:
    with pytest.raises(UkiError):
        DenseIndex(2).add(["c"], ["r"], np.ones((1, 3), np.float32))
    with pytest.raises(UkiError):
        DenseIndex(2).add(["c", "d"], ["r"], np.ones((2, 2), np.float32))
    with pytest.raises(UkiError):
        DenseIndex(2).add(["c"], ["r"], np.array([[np.nan, 1.0]], np.float32))


def test_save_load_round_trip_and_corruption(tmp_path: Path) -> None:
    d = DenseIndex(2).add(["c1", "c2"], ["r1", "r2"], np.array([[1, 0], [0, 1]], np.float32))
    d.save(tmp_path / "dense")
    back = DenseIndex.load(tmp_path / "dense")
    assert back.ids == d.ids and back.records == d.records and np.array_equal(back.vectors, d.vectors)
    (tmp_path / "dense.f32").write_bytes(b"\x00" * 5)
    with pytest.raises(UkiError):
        DenseIndex.load(tmp_path / "dense")
    DenseIndex(3).save(tmp_path / "empty")
    assert DenseIndex.load(tmp_path / "empty").vectors is None


def test_hybrid_finds_a_paraphrase_that_bm25_misses(tmp_path: Path) -> None:
    lex, dense = build(tmp_path)
    query = "где взять книги почитать"  # Russian query, Kazakh note: no shared stem
    assert lex.search(query, k=3) == ()
    hits = HybridRetriever(lex, dense, Topics()).search(query, k=1)
    assert len(hits) == 1 and "Кітапханада" in hits[0].text and hits[0].score > 0
    lex.close()


def test_hybrid_keeps_exact_lexical_matches_on_top(tmp_path: Path) -> None:
    lex, dense = build(tmp_path)
    hits = HybridRetriever(lex, dense, Topics()).search("футбол матч", k=2)
    assert "футбол" in hits[0].text
    lex.close()


def test_retriever_validation_and_empty_query(tmp_path: Path) -> None:
    lex, dense = build(tmp_path)
    with pytest.raises(ValueError):
        HybridRetriever(lex, DenseIndex(9), Topics())
    r = HybridRetriever(lex, dense, Topics())
    with pytest.raises(ValueError):
        r.search("x", k=0)
    assert r.search("   ", k=3) == ()
    lex.close()


def test_get_and_chunks_of(tmp_path: Path) -> None:
    lex, _ = build(tmp_path)
    r = rec(DOCS[0], 0)
    chunks = lex.chunks_of(r.id)
    assert chunks and lex.get([chunks[0].chunk_id, "missing", chunks[0].chunk_id]) == (chunks[0],)
    lex.close()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (cyrl_to_latn("Ертең кітапханаға барамын"), "Ертең кітапханаға барамын"),  # Latin-2021 with diacritics
        ("kitaphanaga baramyn", "кітапханаға барамын"),  # keyboard translit, Kazakh without diacritics
        ("gde shkola", "где школа"),  # keyboard translit, Russian
        ("Где находится школа?", "Где находится школа?"),
        ("where is the library", "where is the library"),
    ],
)
def test_dense_query_reads_latin_typed_kazakh_and_russian_back_into_cyrillic(query: str, expected: str) -> None:
    got = dense_query(query)
    assert detect_one(got).script == detect_one(expected).script
    # translit is lossy (h: х/һ, ı: и/й, no Kazakh letters on the keyboard): compare folded, near not equal
    assert SequenceMatcher(None, kk_fold(got), kk_fold(expected)).ratio() >= 0.9


def test_hybrid_embeds_the_cyrillic_reading_of_a_translit_query(tmp_path: Path) -> None:
    lex, dense = build(tmp_path)
    seen: list[str] = []

    class Spy(Topics):
        def embed(self, texts: Sequence[str], kind: str) -> npt.NDArray[np.float32]:
            seen.extend(texts)
            return super().embed(texts, kind)

    HybridRetriever(lex, dense, Spy()).search("kitaphanaga", k=1)
    assert seen == ["китапханага"]
    lex.close()
