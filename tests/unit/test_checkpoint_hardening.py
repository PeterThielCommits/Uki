"""Checkpoint store hardening: the accepted pointer must not follow symlinks; a re-save of a step with different content must not be dropped."""

from __future__ import annotations

from pathlib import Path

from uki.runtime.checkpoint import CheckpointStore, TrainState

HASHES = {"base": "b", "tokenizer": "t", "dataset_manifest": "d", "config": "c"}


def test_mark_accepted_does_not_follow_a_planted_symlink(tmp_path: Path) -> None:
    root = tmp_path / "ckpt"
    store = CheckpointStore(root)
    store.save(TrainState(1, 8, HASHES), {"w.bin": b"w"})
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    (root / "accepted.tmp").symlink_to(victim)
    store.mark_accepted(1)
    assert victim.read_text() == "precious"
    assert store.accepted() == 1


def test_mark_accepted_roundtrip_leaves_no_temp_files(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "ckpt")
    store.save(TrainState(2, 16, HASHES), {"w.bin": b"w"})
    store.mark_accepted(2)
    assert store.accepted() == 2
    assert not [p for p in (tmp_path / "ckpt").iterdir() if p.name.endswith(".tmp") or ".tmp" in p.name[:3]]


def test_resaving_a_step_with_different_content_replaces_it(tmp_path: Path) -> None:
    """A second save at the same global_step (e.g. a final save carrying newer thermal stats) was silently dropped:
    save() returned the path of the OLD checkpoint as if the new state had been written."""
    store = CheckpointStore(tmp_path / "ckpt")
    store.save(TrainState(5, 40, HASHES, {"cursor": 1}), {"w.bin": b"old"})
    store.save(TrainState(5, 40, HASHES, {"cursor": 2}), {"w.bin": b"new"})
    got = store.load_latest(HASHES)
    assert got is not None
    state, files = got
    assert state.extra["cursor"] == 2 and files["w.bin"] == b"new"


def test_resaving_identical_content_is_idempotent(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "ckpt")
    first = store.save(TrainState(5, 40, HASHES), {"w.bin": b"same"})
    mtime = (first / "manifest.json").stat().st_mtime_ns
    second = store.save(TrainState(5, 40, HASHES), {"w.bin": b"same"})
    assert second == first and (first / "manifest.json").stat().st_mtime_ns == mtime
