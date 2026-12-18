"""SDK with an on-device embedder (ADR-0035): dense index kept in step with the lexical one, hybrid `ask` with the
Kazakh letter restorer, catch-up after a failed import or a late embedder, `status` and `forget`."""

from __future__ import annotations

import base64
import json
import zlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from uki.core.schema import is_valid
from uki.rag.hybrid import DenseIndex
from uki.rag.index import RagIndex
from uki.sdk import Bridge, DeviceConfig, ask, forget, import_files, status

SALT = b"sdk-hybrid-salt-16b"
TOPICS = (("кітап", "книг", "библиотек", "оқу", "читат"), ("футбол", "доп", "матч"), ("тамақ", "еда", "суп", "обед"))
NOTES = (
    ("lib.txt", "Кітапханада жаңа кітаптар бар, оқу залы кешке дейін ашық.".encode()),
    ("match.txt", "Вчера смотрели матч, футбол был отличный, счёт два один.".encode()),
    ("soup.txt", "Мама сварила суп на обед, еда получилась очень вкусная.".encode()),
)


class Topics:
    """Toy embedder: one axis per topic keyword (a paraphrase without shared stems still matches) plus a small
    content hash, so different texts never get identical vectors. Records every call for the assertions."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def embed(self, texts: Sequence[str], kind: str) -> npt.NDArray[np.float32]:
        self.calls.append((kind, tuple(texts)))
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            low = t.lower()
            for j, words in enumerate(TOPICS):
                out[i, j] = sum(w in low for w in words)
            out[i, self.dim - 1] = 0.01 * (zlib.crc32(low.encode()) % 7)
        return out

    def passages(self) -> int:
        return sum(len(t) for k, t in self.calls if k == "passage")

    def queries(self) -> list[str]:
        return [t for k, ts in self.calls if k == "query" for t in ts]


class Broken(Topics):
    def embed(self, texts: Sequence[str], kind: str) -> npt.NDArray[np.float32]:
        raise RuntimeError("runtime crashed")


def _cfg(root: Path, embedder: Topics | None = None) -> DeviceConfig:
    return DeviceConfig(root, None, SALT, embedder=embedder)


def _lexical_ids(root: Path) -> set[str]:
    with RagIndex(str(root / "rag.sqlite")) as rag:
        return {c for c, _ in rag.chunk_ids()}


def test_without_an_embedder_nothing_dense_is_written_and_ask_is_bm25(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    rep = import_files(cfg, NOTES)
    assert rep.chunks_indexed > 0 and rep.chunks_embedded == 0
    assert not (tmp_path / "dense.json").exists() and not (tmp_path / "dense.f32").exists()
    st = status(cfg)
    assert st["retrieval"] == "bm25" and st["dense_chunks"] == 0
    assert ask(cfg, "читать книги") == ()  # no shared stem: BM25 alone cannot find the library note


def test_import_embeds_exactly_the_indexed_chunks(tmp_path: Path) -> None:
    emb = Topics()
    cfg = _cfg(tmp_path, emb)
    rep = import_files(cfg, NOTES)
    assert rep.chunks_embedded == rep.chunks_indexed == emb.passages() > 0
    dense = DenseIndex.load(tmp_path / "dense")
    assert set(dense.ids) == _lexical_ids(tmp_path) and dense.dim == emb.dim
    st = status(cfg)
    assert st["retrieval"] == "hybrid" and st["dense_chunks"] == st["rag_chunks"] == rep.chunks_indexed


def test_reimporting_the_same_files_embeds_nothing_new(tmp_path: Path) -> None:
    emb = Topics()
    cfg = _cfg(tmp_path, emb)
    first = import_files(cfg, NOTES)
    again = import_files(cfg, NOTES)
    assert again.chunks_indexed == 0 and again.chunks_embedded == 0
    assert emb.passages() == first.chunks_embedded


def test_hybrid_ask_finds_a_paraphrase_that_bm25_misses(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, Topics())
    import_files(cfg, NOTES)
    hits = ask(cfg, "читать книги", k=1)
    assert len(hits) == 1 and "Кітапханада" in hits[0].text and hits[0].score > 0
    assert all(h.score > 0 for h in ask(cfg, "футбол", k=3))


def test_dense_query_is_restored_from_the_users_own_kazakh_texts(tmp_path: Path) -> None:
    emb = Topics()
    cfg = _cfg(tmp_path, emb)
    import_files(cfg, NOTES)
    ask(cfg, "кытапханада жана кытаптар бар ма")  # Kazakh typed on a Russian keyboard (і → ы, ң → н)
    assert emb.queries()[-1] == "кітапханада жаңа кітаптар бар ма"
    ask(cfg, "Вчера был матч")  # Russian is left alone
    assert emb.queries()[-1] == "Вчера был матч"


def test_restorer_learns_texts_imported_after_the_first_question(tmp_path: Path) -> None:
    emb = Topics()
    cfg = _cfg(tmp_path, emb)
    import_files(cfg, NOTES)
    ask(cfg, "футбол")
    import_files(cfg, (("trip.txt", "Біз Шымкентке барып, Түркістанды аралаймыз. Шымкентке жазда барамыз.".encode()),))
    ask(cfg, "Шымкентке барып Туркистанды аралаймыз")
    assert emb.queries()[-1] == "Шымкентке барып Түркістанды аралаймыз"


def test_a_device_that_indexed_before_it_had_an_embedder_is_caught_up_on_the_next_import(tmp_path: Path) -> None:
    import_files(_cfg(tmp_path), NOTES[:2])
    emb = Topics()
    rep = import_files(_cfg(tmp_path, emb), NOTES[2:])
    assert rep.chunks_embedded > rep.chunks_indexed  # the two older notes are embedded too
    assert set(DenseIndex.load(tmp_path / "dense").ids) == _lexical_ids(tmp_path)


def test_a_failed_embedder_keeps_the_lexical_import_and_the_next_import_catches_up(tmp_path: Path) -> None:
    files = [{"name": NOTES[0][0], "data_b64": base64.b64encode(NOTES[0][1]).decode()}]
    req = {"v": 1, "id": "r1", "method": "import", "params": {"files": files}}
    out = json.loads(Bridge(_cfg(tmp_path, Broken())).handle(json.dumps(req)))
    assert out == {"v": 1, "id": "r1", "ok": False, "error": "E_BACKEND_ERROR"} and is_valid("sdk_response.v1", out)
    assert _lexical_ids(tmp_path) and not (tmp_path / "dense.json").exists()
    cfg = _cfg(tmp_path, Topics())
    assert status(cfg)["retrieval"] == "bm25"  # no dense index yet: ask stays BM25 instead of failing
    rep = import_files(cfg, NOTES[1:2])
    assert set(DenseIndex.load(tmp_path / "dense").ids) == _lexical_ids(tmp_path) and rep.chunks_embedded > 1


def test_a_different_embedder_rebuilds_the_dense_index_and_ask_never_mixes_dimensions(tmp_path: Path) -> None:
    import_files(_cfg(tmp_path, Topics(4)), NOTES)
    wider = Topics(6)
    cfg = _cfg(tmp_path, wider)
    assert status(cfg)["retrieval"] == "bm25" and ask(cfg, "футбол")  # stale index is ignored, BM25 answers
    assert wider.queries() == []
    rep = import_files(cfg, (("x.txt", "Ертең футбол матчы болады.".encode()),))
    dense = DenseIndex.load(tmp_path / "dense")
    assert dense.dim == 6 and set(dense.ids) == _lexical_ids(tmp_path) and rep.chunks_embedded == len(dense.ids)


def test_forget_removes_the_dense_index(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, Topics())
    import_files(cfg, NOTES)
    assert (tmp_path / "dense.json").exists() and (tmp_path / "dense.f32").exists()
    forget(cfg)
    assert list(tmp_path.iterdir()) == []
    assert status(cfg)["retrieval"] == "bm25" and ask(cfg, "футбол") == ()


def test_bridge_status_reports_hybrid_retrieval(tmp_path: Path) -> None:
    br = Bridge(_cfg(tmp_path, Topics()))
    import_files(_cfg(tmp_path, Topics()), NOTES)
    out = json.loads(br.handle(json.dumps({"v": 1, "id": "s", "method": "status", "params": {}})))
    assert is_valid("sdk_response.v1", out) and out["result"]["retrieval"] == "hybrid"
    assert out["result"]["dense_chunks"] == out["result"]["rag_chunks"] > 0


def test_embedder_is_not_part_of_config_equality_or_repr(tmp_path: Path) -> None:
    a, b = _cfg(tmp_path, Topics()), _cfg(tmp_path, Topics())
    assert a == b and "Topics" not in repr(a) and replace(a, embedder=None) == a


@pytest.mark.parametrize("n_files", [1, 3])
def test_embedder_calls_are_batched(tmp_path: Path, n_files: int, monkeypatch: pytest.MonkeyPatch) -> None:
    import uki.sdk.device as dev

    monkeypatch.setattr(dev, "EMBED_BATCH", 1)
    emb = Topics()
    rep = import_files(_cfg(tmp_path, emb), NOTES[:n_files])
    passage_calls = [ts for k, ts in emb.calls if k == "passage"]
    assert len(passage_calls) == rep.chunks_embedded and all(len(ts) == 1 for ts in passage_calls)


def test_dense_index_is_read_once_per_change_not_once_per_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _cfg(tmp_path, Topics())
    import_files(cfg, NOTES[:2])
    loads: list[Path] = []
    real = DenseIndex.load

    def counting(path: Path) -> DenseIndex:
        loads.append(path)
        return real(path)

    monkeypatch.setattr(DenseIndex, "load", staticmethod(counting))
    for q in ("футбол", "книги", "матч"):
        ask(cfg, q)
    assert len(loads) <= 1
    import_files(cfg, NOTES[2:])  # rewrites the index: the next question sees the new vectors
    assert "суп" in ask(cfg, "обед суп", k=1)[0].text


# --- review findings: crash between the two dense writes, forget and in-memory state, model identity -----------------
def test_a_dense_pair_torn_by_a_crash_is_rebuilt_instead_of_breaking_the_device(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, Topics())
    import_files(cfg, NOTES)
    meta = json.loads((tmp_path / "dense.json").read_text())
    meta["ids"].append("chunk_written_before_the_crash")
    meta["records"].append("rec_x")
    (tmp_path / "dense.json").write_text(json.dumps(meta))  # .json replaced, .f32 not: the pair no longer matches
    assert status(cfg)["retrieval"] == "bm25" and ask(cfg, "футбол")
    rep = import_files(cfg, (("x.txt", "Ертең футбол матчы болады.".encode()),))
    assert rep.chunks_embedded == len(_lexical_ids(tmp_path))  # rebuilt from scratch
    assert set(DenseIndex.load(tmp_path / "dense").ids) == _lexical_ids(tmp_path)
    assert status(cfg)["retrieval"] == "hybrid"


def test_forget_drops_what_was_learned_in_memory_from_the_forgotten_texts(tmp_path: Path) -> None:
    emb = Topics()
    cfg = _cfg(tmp_path, emb)
    import_files(cfg, (("trip.txt", "Біз Шымкентке барып, Түркістанды аралаймыз. Шымкентке жазда барамыз.".encode()),))
    ask(cfg, "Шымкентке барып Туркистанды аралаймыз")
    assert emb.queries()[-1] == "Шымкентке барып Түркістанды аралаймыз"
    forget(cfg)
    # same chunk count, different text: nothing learned from the forgotten note may steer the restoration
    import_files(cfg, (("other.txt", "Ертең таңертең кітапханаға барамын, оқу залы ашық.".encode()),))
    ask(cfg, "Шымкентке барып Туркистанды аралаймыз")
    assert "Түркістанды" not in emb.queries()[-1]  # the forgotten note's spelling is gone from the restorer


def test_a_different_model_with_the_same_dimension_rebuilds_when_the_app_names_it(tmp_path: Path) -> None:
    import_files(replace(_cfg(tmp_path, Topics()), embedder_id="e5-base@d128750"), NOTES)
    new = Topics()
    cfg = replace(_cfg(tmp_path, new), embedder_id="e5-small@0000000")
    assert status(cfg)["retrieval"] == "bm25" and ask(cfg, "футбол") and new.queries() == []
    rep = import_files(cfg, NOTES[:1])
    assert rep.chunks_embedded == len(_lexical_ids(tmp_path)) and status(cfg)["retrieval"] == "hybrid"
    assert (tmp_path / "dense.model").read_text() == "e5-small@0000000"
    forget(cfg)
    assert list(tmp_path.iterdir()) == []


def test_hybrid_returns_k_hits_even_when_the_dense_index_lists_a_chunk_the_lexical_one_lost(tmp_path: Path) -> None:
    from uki.rag.hybrid import HybridRetriever

    emb = Topics()
    import_files(_cfg(tmp_path, emb), NOTES)
    dense = DenseIndex.load(tmp_path / "dense")
    orphan = dense.add(["ghost"], ["rec_ghost"], emb.embed(["футбол матч футбол матч"], "passage"))
    with RagIndex(str(tmp_path / "rag.sqlite")) as rag:
        hits = HybridRetriever(rag, orphan, emb).search("футбол", k=3)
    assert len(hits) == 3 and "ghost" not in {h.chunk_id for h in hits}


@pytest.mark.parametrize("damage", ["same-size", "duplicate", "invalid-id", "dimension"])
def test_damaged_dense_index_falls_back_then_rebuilds(tmp_path: Path, damage: str) -> None:
    cfg = _cfg(tmp_path, Topics())
    import_files(cfg, NOTES)
    path = tmp_path / "dense.json"
    meta = json.loads(path.read_bytes())
    if damage == "same-size":
        vectors = tmp_path / "dense.f32"
        vectors.write_bytes(bytes(vectors.stat().st_size))
    elif damage == "duplicate":
        meta["ids"][1] = meta["ids"][0]
    elif damage == "invalid-id":
        meta["records"][0] = []
    else:
        meta["dim"] = -1
    path.write_text(json.dumps(meta))
    assert status(cfg)["retrieval"] == "bm25"
    assert import_files(cfg, NOTES[:1]).chunks_embedded == len(_lexical_ids(tmp_path))
    assert status(cfg)["retrieval"] == "hybrid"


def test_unreadable_model_marker_triggers_rebuild(tmp_path: Path) -> None:
    cfg = replace(_cfg(tmp_path, Topics()), embedder_id="model-v1")
    import_files(cfg, NOTES)
    marker = tmp_path / "dense.model"
    marker.write_bytes(b"\xff")
    assert status(cfg)["retrieval"] == "bm25"
    assert ask(cfg, "футбол")
    assert import_files(cfg, NOTES[:1]).chunks_embedded == len(_lexical_ids(tmp_path))
    assert marker.read_text() == cfg.embedder_id
