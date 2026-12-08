"""M7 RAG v0: chunking with source offsets, FTS5 BM25 index, secrets policy (Q5), delete-by-source."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.ingest.base import ImportContext, make_record
from uki.rag.chunk import chunk_record
from uki.rag.index import RagIndex

CTX = ImportContext("owner", "test")


def _rec(text: str, uri: str = "a.md"):
    return make_record(source_type="md", ctx=ImportContext("owner", uri), loc={}, text=text, ts="2026-01-01T00:00:00Z", role="user")


DOC_RU = "# Экономика\n\n- **Спрос** — количество товара, которое покупатели готовы купить.\n- **Инфляция** — рост общего уровня цен.\n"
DOC_KK = "# Тарих\n\n- **Жүздер** — қазақ руларының үш бірлестігі.\n- **Хандық** — Керей мен Жәнібек құрған мемлекет.\n"


def test_chunks_keep_exact_source_offsets() -> None:
    rec = _rec("\n".join(f"Абзац номер {i} про спрос и предложение." for i in range(200)))
    chunks = chunk_record(rec, max_tokens=60, overlap=0.15)
    assert len(chunks) > 3
    for c in chunks:
        assert rec.text[c.start : c.end] == c.text
        assert c.record_id == rec.id
    assert chunks[1].start < chunks[0].end  # overlap


@settings(max_examples=60, deadline=None)
@given(st.text(min_size=1, max_size=3000))
def test_chunking_never_raises_and_covers_text(text: str) -> None:
    if not text.strip():
        return
    rec = _rec(text)
    chunks = chunk_record(rec, max_tokens=40)
    covered = set()
    for c in chunks:
        assert rec.text[c.start : c.end] == c.text
        covered.update(range(c.start, c.end))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())


def test_search_finds_definition_ru_and_kk_inflected() -> None:
    idx = RagIndex()
    r1, r2 = _rec(DOC_RU, "ru.md"), _rec(DOC_KK, "kk.md")
    idx.add(chunk_record(r1, max_tokens=12) + chunk_record(r2, max_tokens=12))
    assert idx.search("что такое инфляции", k=1)[0].record_id == r1.id  # inflected form
    assert idx.search("жүздердің тарихы", k=1)[0].record_id == r2.id  # KZ agglutinative suffix



@pytest.mark.parametrize("q", ["jüzder", "juzder", "жуздер", "хандык", "Jüzderdıñ tarihy"])
def test_kk_latin_and_russian_keyboard_spellings(q: str) -> None:
    """2021 Latin, informal translit and Cyrillic typed without Kazakh letters (S-13, S-14)."""
    idx = RagIndex()
    r1, r2 = _rec(DOC_RU, "ru.md"), _rec(DOC_KK, "kk.md")
    idx.add(chunk_record(r1, max_tokens=12) + chunk_record(r2, max_tokens=12))
    hits = idx.search(q, k=1)
    assert hits and hits[0].record_id == r2.id


def test_hit_carries_citation() -> None:
    idx = RagIndex()
    rec = _rec(DOC_RU)
    idx.add(chunk_record(rec))
    hit = idx.search("спрос", k=1)[0]
    assert rec.text[hit.start : hit.end] == hit.text and hit.score > 0


@pytest.mark.parametrize("q", ['"; DROP TABLE chunks; --', "спрос OR NOT *", "NEAR(a b)", "'", "", "   ", "***"])
def test_hostile_queries_are_safe(q: str) -> None:
    idx = RagIndex()
    idx.add(chunk_record(_rec(DOC_RU)))
    idx.search(q, k=3)  # must not raise
    assert idx.search("спрос", k=1)  # table still intact


def test_secrets_never_indexed() -> None:
    idx = RagIndex()
    rec = _rec("Мой пароль: Zx9!secretQ и карта 4111 1111 1111 1111\n\nОбычный абзац про погоду.")
    report = idx.add(chunk_record(rec, max_tokens=8))
    assert report.skipped_secret >= 1
    assert not idx.search("Zx9 secretQ", k=5)
    assert not idx.search("4111", k=5)


def test_add_is_idempotent_and_delete_by_source_forgets() -> None:
    idx = RagIndex()
    rec = _rec(DOC_RU)
    chunks = chunk_record(rec)
    first = idx.add(chunks)
    second = idx.add(chunks)
    assert first.added == len(chunks) and second.added == 0
    assert idx.delete_record(rec.id) == len(chunks)
    assert idx.search("спрос", k=5) == ()
    assert idx.count() == 0


def test_search_k_validated() -> None:
    with pytest.raises(ValueError):
        RagIndex().search("x", k=0)
