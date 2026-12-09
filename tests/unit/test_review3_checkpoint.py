"""Review 3: checkpoint store — rollback timeline, malformed manifests, re-save crash window, name regexes."""

import hashlib
import json
import os
from pathlib import Path

import pytest

import uki.runtime.checkpoint as ck
from uki.core.errors import ErrorCode, UkiError
from uki.runtime.checkpoint import CheckpointStore, TrainState

H = {"base": "b", "tokenizer": "t", "dataset_manifest": "d", "config": "c"}


def _save(st: CheckpointStore, step: int, tag: bytes) -> Path:
    return st.save(TrainState(step, step * 10, H), {"w.bin": tag})


def _sha(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


# --- 1: rollback timeline ----------------------------------------------------------------------------------------------
def test_resume_after_rollback_loads_what_was_just_written(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path, keep=2)
    _save(st, 1, b"n1-1")
    st.mark_accepted(1)
    _save(st, 2, b"n1-2")
    _save(st, 3, b"n1-3")  # Guard rolls 2..3 back
    got = st.load_accepted(H)
    assert got is not None and got[0].global_step == 1
    _save(st, 2, b"after-rollback-2")
    latest = st.load_latest(H)
    assert latest is not None and latest[0].global_step == 2 and latest[1]["w.bin"] == b"after-rollback-2"
    assert st.steps() == (1, 2)  # rejected step 3 is not a valid timeline any more


def test_save_below_newest_is_never_pruned_and_returns_existing_path(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path, keep=1)
    _save(st, 5, b"old")
    d = _save(st, 1, b"new")
    assert d.exists()
    assert st.steps() == (1,)
    latest = st.load_latest(H)
    assert latest is not None and latest[1]["w.bin"] == b"new"


def test_newer_steps_than_written_are_dropped_but_accepted_is_kept(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path, keep=3)
    for s in (1, 2, 3):
        _save(st, s, bytes([s]))
    st.mark_accepted(3)
    _save(st, 1, b"redo")  # accepted step 3 stays: it is the rollback target
    assert st.steps() == (1, 3)


# --- 3: malformed manifests / state are skipped -------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["files_is_list", "state_is_list", "manifest_is_list", "hashes_not_dict"])
def test_malformed_newer_checkpoint_is_skipped(tmp_path: Path, case: str) -> None:
    st = CheckpointStore(tmp_path)
    _save(st, 1, b"good")
    d = tmp_path / "ckpt-00000002"
    d.mkdir()
    if case == "files_is_list":
        (d / "state.json").write_bytes(b"{}")
        (d / "manifest.json").write_text(json.dumps({"files": ["state.json"]}))
    elif case == "manifest_is_list":
        (d / "manifest.json").write_text(json.dumps([1]))
    else:
        body = b"[1]" if case == "state_is_list" else json.dumps(
            {"ckpt_version": 1, "global_step": 2, "tokens_seen": 0, "hashes": [["base", "b"]], "extra": {}}).encode()
        (d / "state.json").write_bytes(body)
        (d / "manifest.json").write_text(json.dumps({"files": {"state.json": _sha(body)}}))
    got = st.load_latest(H)
    assert got is not None and got[0].global_step == 1


def test_only_malformed_checkpoints_is_corrupt(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    d = tmp_path / "ckpt-00000002"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"files": ["state.json"]}))
    with pytest.raises(UkiError) as e:
        st.load_latest(H)
    assert e.value.code is ErrorCode.E_CHECKPOINT_CORRUPT


# --- 10: crash between moving the committed copy aside and renaming the new one in ------------------------------------
def _crash_on_second_replace(monkeypatch: pytest.MonkeyPatch) -> None:
    real, calls = os.replace, []

    def crashing(a: object, b: object) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise SystemExit("power loss")
        real(a, b)  # type: ignore[arg-type]

    monkeypatch.setattr(ck.os, "replace", crashing)


def test_resave_crash_window_recovers_committed_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = CheckpointStore(tmp_path, keep=2)
    _save(st, 4, b"step4")
    _save(st, 5, b"step5-run1")
    with monkeypatch.context() as m:
        _crash_on_second_replace(m)
        with pytest.raises(SystemExit):
            _save(st, 5, b"step5-run2")
    st2 = CheckpointStore(tmp_path)
    got = st2.load_latest(H)
    assert got is not None and got[0].global_step == 5 and got[1]["w.bin"] == b"step5-run1"
    _save(st2, 6, b"step6")
    assert st2.steps() == (5, 6)  # the recovered copy was not pruned as debris


def test_resave_crash_window_recovery_also_from_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = CheckpointStore(tmp_path, keep=2)
    _save(st, 5, b"a")
    with monkeypatch.context() as m:
        _crash_on_second_replace(m)
        with pytest.raises(SystemExit):
            _save(st, 5, b"b")
    assert CheckpointStore(tmp_path).steps() == (5,)


# --- regex: names ending in a newline -------------------------------------------------------------------------------
def test_dir_name_with_trailing_newline_is_not_a_step(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    (tmp_path / "ckpt-00000003\n").mkdir()
    assert st.steps() == ()
    assert st.load_latest(H) is None  # fresh start, not E_CHECKPOINT_CORRUPT


def test_file_name_with_trailing_newline_is_refused(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    with pytest.raises(ValueError):
        st.save(TrainState(1, 0, H), {"w.bin\n": b"x"})
