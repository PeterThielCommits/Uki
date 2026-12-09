"""A failed or crashed `put` must not leave `.tmp-*` directories behind (they are hidden from the pruner)."""

from __future__ import annotations

from pathlib import Path

import pytest

import uki.runtime.adapters as adapters
from uki.eval.guard import Decision
from uki.runtime.adapters import AdapterStore, BaseSpec, make_header

KEY = b"k" * 32
BASE = BaseSpec("Qwen/Qwen3-1.7B", "70d244c", "tok-hash", "q4_group64")


def _hdr(aid: str):
    return make_header(aid, BASE, rank=16, alpha=32, targets=("q_proj",), night_index=1, parent=None,
                       dataset_hash="sha256:d", config_hash="sha256:c", tokens_seen=10, seed=42, backend="ref")  # fmt: skip


def _tmp_dirs(root: Path) -> list[str]:
    return sorted(p.name for p in root.iterdir() if p.name.startswith(".tmp-"))


def test_failed_put_removes_its_temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    real, calls = adapters.atomic_write, []

    def flaky(path: Path, data: bytes) -> None:
        calls.append(path.name)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        real(path, data)

    monkeypatch.setattr(adapters, "atomic_write", flaky)
    with pytest.raises(OSError):
        st.put(_hdr("ad_1"), b"weights")
    assert _tmp_dirs(tmp_path) == []
    monkeypatch.setattr(adapters, "atomic_write", real)
    st.put(_hdr("ad_1"), b"weights")  # the id was never taken by the failed attempt
    assert st.load("ad_1")[1] == b"weights"


def test_crash_leftovers_are_pruned_on_the_next_apply(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    (tmp_path / ".tmp-crashed").mkdir()
    (tmp_path / ".tmp-crashed" / "weights.bin").write_bytes(b"x" * 10)
    st.put(_hdr("ad_1"), b"w")
    assert st.apply(Decision("accepted", scale=1.0), "ad_1") == "ad_1"
    assert _tmp_dirs(tmp_path) == []
