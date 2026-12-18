"""M7 RAG v0: chunking with source offsets, FTS5 BM25 index, secrets policy (Q5), delete-by-source."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.ingest.base import ImportContext, make_record
from uki.rag.chunk import chunk_record
from uki.rag.index import RagIndex

CTX = ImportContext("owner", "test")


def _rec(text: str, uri: str = "a.md"):
    return make_record(
        source_type="md", ctx=ImportContext("owner", uri), loc={}, text=text, ts="2026-01-01T00:00:00Z", role="user"
    )


DOC_RU = "# Экономика\n\n- **Спрос** — количество товара, которое покупатели готовы купить.\n- **Инфляция** — рост общего уровня цен.\n"
DOC_KK = "# Тарих\n\n- **Жүздер** — қазақ руларының үш бірлестігі.\n- **Хандық** — Керей мен Жәнібек құрған мемлекет.\n"


@pytest.fixture
def rag():
    """Factory for RagIndex instances that are closed when the test ends (no leaked SQLite handles)."""
    opened: list[RagIndex] = []

    def make(path: str = ":memory:") -> RagIndex:
        idx = RagIndex(path)
        opened.append(idx)
        return idx

    yield make
    for idx in opened:
        idx.close()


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


def test_search_finds_definition_ru_and_kk_inflected(rag) -> None:
    idx = rag()
    r1, r2 = _rec(DOC_RU, "ru.md"), _rec(DOC_KK, "kk.md")
    idx.add_record(r1, max_tokens=12)
    idx.add_record(r2, max_tokens=12)
    assert idx.search("что такое инфляции", k=1)[0].record_id == r1.id  # inflected form
    assert idx.search("жүздердің тарихы", k=1)[0].record_id == r2.id  # KZ agglutinative suffix


@pytest.mark.parametrize("q", ["jüzder", "juzder", "жуздер", "хандык", "Jüzderdıñ tarihy"])
def test_kk_latin_and_russian_keyboard_spellings(q: str, rag) -> None:
    """2021 Latin, informal translit and Cyrillic typed without Kazakh letters (S-13, S-14)."""
    idx = rag()
    r1, r2 = _rec(DOC_RU, "ru.md"), _rec(DOC_KK, "kk.md")
    idx.add_record(r1, max_tokens=12)
    idx.add_record(r2, max_tokens=12)
    hits = idx.search(q, k=1)
    assert hits and hits[0].record_id == r2.id


def test_hit_carries_citation(rag) -> None:
    idx = rag()
    rec = _rec(DOC_RU)
    idx.add_record(rec)
    hit = idx.search("спрос", k=1)[0]
    assert rec.text[hit.start : hit.end] == hit.text and hit.score > 0


@pytest.mark.parametrize("q", ['"; DROP TABLE chunks; --', "спрос OR NOT *", "NEAR(a b)", "'", "", "   ", "***"])
def test_hostile_queries_are_safe(q: str, rag) -> None:
    idx = rag()
    idx.add_record(_rec(DOC_RU))
    idx.search(q, k=3)  # must not raise
    assert idx.search("спрос", k=1)  # table still intact


def test_secrets_never_indexed(rag) -> None:
    idx = rag()
    rec = _rec("Мой пароль: Zx9!secretQ и карта 4111 1111 1111 1111\n\nОбычный абзац про погоду.")
    report = idx.add_record(rec, max_tokens=8)
    assert report.skipped_secret >= 1
    assert not idx.search("Zx9 secretQ", k=5)
    assert not idx.search("4111", k=5)


def test_add_is_idempotent_and_delete_by_source_forgets(rag) -> None:
    idx = rag()
    rec = _rec(DOC_RU)
    chunks = chunk_record(rec)
    first = idx.add_record(rec)
    second = idx.add_record(rec)
    assert first.added == len(chunks) and second.added == 0
    assert idx.delete_record(rec.id) == len(chunks)
    assert idx.search("спрос", k=5) == ()
    assert idx.count() == 0


def test_search_k_validated(rag) -> None:
    with pytest.raises(ValueError):
        rag().search("x", k=0)


# --- security review of c18828f -------------------------------------------------------------


def test_secret_split_across_chunk_boundary_is_not_indexed(rag) -> None:
    """HIGH: the half without the keyword ('hunter2xyz w254 ...') passed a per-chunk check."""
    words = " ".join(f"w{i}" for i in range(253))
    rec = _rec(f"{words} пароль: hunter2xyz " + " ".join(f"v{i}" for i in range(300)))
    idx = rag()
    idx.add_record(rec)
    assert not idx.search("hunter2xyz", k=5)


@pytest.mark.parametrize("max_tokens", [1, 2, 3, 5])
def test_grouped_iin_never_rebuildable_from_stored_chunks(max_tokens: int, rag) -> None:
    import random

    from uki.synth.numbers import make_iin

    iin = make_iin(random.Random(3))
    grouped = f"{iin[:4]} {iin[4:8]} {iin[8:]}"
    idx = rag()
    idx.add_record(_rec(f"мой ИИН {grouped} спасибо, обычный текст дальше"), max_tokens=max_tokens)
    stored = " ".join(h.text for h in idx.search("ИИН спасибо обычный текст дальше", k=100))
    assert not any(g in stored for g in (iin[:4], iin[4:8], iin[8:]))


def test_deleted_text_not_left_in_file(tmp_path, rag) -> None:
    path = tmp_path / "rag.sqlite"
    idx = rag(str(path))
    rec = _rec("Уникальнаястрока Ксилофонище про заметку")
    idx.add_record(rec)
    idx.delete_record(rec.id)
    idx.close()
    raw = path.read_bytes()
    assert "Ксилофонище".encode() not in raw and "ксилофонище".encode() not in raw


def test_insert_scales_linearly(rag) -> None:
    import time

    idx = rag()
    rec = _rec("\n".join(f"строка номер {i} про разное" for i in range(4000)))
    t0 = time.perf_counter()
    idx.add_record(rec, max_tokens=5, overlap=0.0)
    assert time.perf_counter() - t0 < 3.0  # was ~1.5 s for 4k chunks and quadratic


def test_query_caps_and_short_terms() -> None:
    from uki.rag.index import build_match

    assert build_match("и в на") is None  # one-letter terms match everything
    m = build_match("а" * 5_000_000)
    assert m is not None and len(m) < 200


def test_chunk_ids_and_texts_follow_insertion_order_and_forget_deleted_records(rag) -> None:
    idx = rag()
    ru, kk = _rec(DOC_RU, "ru.md"), _rec(DOC_KK, "kk.md")
    idx.add_record(ru)
    idx.add_record(kk)
    ids = idx.chunk_ids()
    assert [r for _, r in ids] == [ru.id] * len(chunk_record(ru)) + [kk.id] * len(chunk_record(kk))
    assert list(idx.iter_texts()) == [h.text for c, _ in ids for h in idx.get([c])]
    idx.delete_record(ru.id)
    assert {r for _, r in idx.chunk_ids()} == {kk.id} and all("Спрос" not in t for t in idx.iter_texts())


def test_overlapping_chunks_remain_excluded_until_the_secret_ends(rag) -> None:
    idx = rag()
    text = "alpha beta gamma delta 4111 1111 1111 1111 apple pear lemon plum"
    rec = _rec(text)
    report = idx.add_record(rec, max_tokens=4, overlap=0.75)
    assert report.added == 2 and report.skipped_secret == 7
    assert set(idx.iter_texts()) == {"alpha beta gamma delta", "apple pear lemon plum"}
