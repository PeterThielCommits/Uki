"""U3: atomic checkpoints (F.2), chunk runner and chaos-resume (8.6). Evals C12–C15."""

import json
import random
from pathlib import Path

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.runtime.checkpoint import CheckpointStore, TrainState
from uki.runtime.chunk import ChunkLimits, run_chunk
from uki.runtime.refbackend import RefBackend, RefConfig

HASHES = {"base": "b1", "tokenizer": "t1", "dataset_manifest": "d1", "config": "c1"}


def _state(step: int) -> TrainState:
    return TrainState(global_step=step, tokens_seen=step * 10, hashes=HASHES)


# --- C12 atomic write + retention ----------------------------------------------------------------------------------------
def test_save_writes_manifest_and_no_tmp_dirs(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    d = st.save(_state(3), {"adapter.bin": b"abc"})
    manifest = json.loads((d / "manifest.json").read_text())
    assert set(manifest["files"]) == {"adapter.bin", "state.json"}
    assert not list(tmp_path.glob("*.tmp-*"))


def test_retention_keeps_two_latest_plus_accepted(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path, keep=2)
    for s in range(1, 4):
        st.save(_state(s), {"a": bytes([s])})
    st.mark_accepted(1) if (tmp_path / "ckpt-00000001").exists() else None
    st.save(_state(4), {"a": b"4"})
    st.mark_accepted(4)
    st.save(_state(5), {"a": b"5"})
    st.save(_state(6), {"a": b"6"})
    assert st.steps() == (4, 5, 6)


def test_leftover_tmp_dir_from_crash_is_ignored_and_cleaned(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    st.save(_state(1), {"a": b"1"})
    (tmp_path / "ckpt.tmp-00000002").mkdir()
    (tmp_path / "ckpt.tmp-00000002" / "a").write_bytes(b"half")
    state, files = st.load_latest(HASHES)
    assert state.global_step == 1 and files["a"] == b"1"
    st.save(_state(3), {"a": b"3"})
    assert not list(tmp_path.glob("ckpt.tmp-*"))


def test_rejects_unsafe_file_names(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    for bad in ("../x", "a/b", "", "state.json", "manifest.json", ".hidden"):
        with pytest.raises(ValueError):
            st.save(_state(1), {bad: b"x"})


# --- C13 corruption fallback -------------------------------------------------------------------------------------------
def test_corrupt_latest_falls_back_to_previous(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    st.save(_state(1), {"a": b"good"})
    d2 = st.save(_state(2), {"a": b"newer"})
    (d2 / "a").write_bytes(b"bitflip")
    state, files = st.load_latest(HASHES)
    assert state.global_step == 1 and files["a"] == b"good"


def test_missing_manifest_counts_as_corrupt(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    st.save(_state(1), {"a": b"good"})
    d2 = st.save(_state(2), {"a": b"x"})
    (d2 / "manifest.json").unlink()
    assert st.load_latest(HASHES)[0].global_step == 1


def test_all_corrupt_raises(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    d = st.save(_state(1), {"a": b"x"})
    (d / "state.json").write_text("{not json")
    with pytest.raises(UkiError) as e:
        st.load_latest(HASHES)
    assert e.value.code is ErrorCode.E_CHECKPOINT_CORRUPT


def test_empty_store_returns_none(tmp_path: Path) -> None:
    assert CheckpointStore(tmp_path).load_latest(HASHES) is None


# --- C14 hash mismatch ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", sorted(HASHES))
def test_hash_mismatch_refuses_resume(tmp_path: Path, key: str) -> None:
    st = CheckpointStore(tmp_path)
    st.save(_state(1), {"a": b"x"})
    with pytest.raises(UkiError) as e:
        st.load_latest({**HASHES, key: "other"})
    assert e.value.code is ErrorCode.E_ADAPTER_INCOMPATIBLE


# --- chunk runner --------------------------------------------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0  # every read advances one "second"
        return self.t


def test_chunk_stops_on_policy_and_saves(tmp_path: Path) -> None:
    be, st = RefBackend(RefConfig()), CheckpointStore(tmp_path)
    calls = iter([None, None, ErrorCode.E_NOT_CHARGING])
    res = run_chunk(be, st, HASHES, ChunkLimits(max_steps=10, max_seconds=1e9, checkpoint_every_s=1e9),
                    clock=Clock(), should_stop=lambda: next(calls))  # fmt: skip
    assert res.stopped_by is ErrorCode.E_NOT_CHARGING
    assert res.steps_done == 2 and st.steps() == (2,)


def test_chunk_respects_max_steps_and_time(tmp_path: Path) -> None:
    be = RefBackend(RefConfig())
    res = run_chunk(be, CheckpointStore(tmp_path), HASHES, ChunkLimits(5, 1e9, 1e9), Clock(), lambda: None)
    assert res.steps_done == 5 and res.stopped_by is None
    be2 = RefBackend(RefConfig())
    res2 = run_chunk(be2, CheckpointStore(tmp_path / "b"), HASHES, ChunkLimits(100, 6.0, 1e9), Clock(), lambda: None)
    assert 0 < res2.steps_done < 100


def test_chunk_saves_on_timer(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path, keep=100)
    run_chunk(RefBackend(RefConfig()), st, HASHES, ChunkLimits(10, 1e9, 4.0), Clock(), lambda: None)
    assert len(st.steps()) >= 3


def test_limits_validation() -> None:
    with pytest.raises(ValueError):
        ChunkLimits(0, 1, 1)


# --- C15 chaos-resume, bit-exact on the CPU reference backend ---------------------------------------------------------
class Killed(Exception):
    pass


class Recording(RefBackend):
    """Logs every step's loss as it happens (what a device log does); a replayed step must match exactly."""

    def __init__(self, curve: dict[int, float]) -> None:
        super().__init__(RefConfig())
        self.curve = curve

    def step(self) -> float:
        loss = super().step()
        if self.global_step in self.curve:
            assert self.curve[self.global_step] == loss, "replayed step diverged"
        self.curve[self.global_step] = loss
        return loss


def _curve(total: int, tmp: Path, kills: set[int]) -> dict[int, float]:
    st, curve, restarts = CheckpointStore(tmp), {}, 0
    while True:
        be = Recording(curve)
        loaded = st.load_latest(HASHES)
        if loaded:
            be.restore(loaded[1])

        def stop(be: RefBackend = be) -> ErrorCode | None:
            if be.global_step in kills:
                kills.discard(be.global_step)
                raise Killed  # simulated SIGKILL: nothing after the last checkpoint survives
            return None

        try:
            run_chunk(be, st, HASHES, ChunkLimits(total - be.global_step, 1e9, 3.0), Clock(), stop)
            return curve
        except Killed:
            restarts += 1
            assert restarts < 1000


@pytest.mark.parametrize("seed", range(50))
def test_chaos_resume_is_bit_exact(tmp_path: Path, seed: int) -> None:
    total = 40
    ref = _curve(total, tmp_path / "ref", set())
    rnd = random.Random(seed)
    kills = set(rnd.sample(range(1, total), k=rnd.randint(1, 6)))
    got = _curve(total, tmp_path / "chaos", kills)
    assert got == ref  # identical floats at every global step


def test_ref_backend_learns() -> None:
    be = RefBackend(RefConfig())
    losses = [be.step() for _ in range(60)]
    assert sum(losses[-10:]) < sum(losses[:10])


def test_restore_rejects_garbage() -> None:
    with pytest.raises(UkiError):
        RefBackend(RefConfig()).restore({"state.npz": b"not an npz"})
