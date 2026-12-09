"""RagIndex owns a SQLite handle: it must be closable by `with` and never leak when construction fails."""

from __future__ import annotations

import gc
import sqlite3
import warnings
from pathlib import Path

import pytest

from uki.rag.index import RagIndex


def test_context_manager_closes_the_handle() -> None:
    with RagIndex() as idx:
        assert idx.count() == 0
    with pytest.raises(sqlite3.ProgrammingError):
        idx.count()


def test_close_is_idempotent() -> None:
    idx = RagIndex()
    idx.close()
    idx.close()


def test_failed_construction_does_not_leak_a_connection(tmp_path: Path) -> None:
    bad = tmp_path / "not-a-db.sqlite"
    bad.write_bytes(b"this is definitely not a sqlite database" * 100)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(sqlite3.DatabaseError):
            RagIndex(str(bad))
        gc.collect()
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)], [str(w.message) for w in caught]
