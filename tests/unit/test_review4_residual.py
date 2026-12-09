"""Review 4: the three risks left open by review 3 (pending adapters, NaN headroom, required checkpoint hashes)."""

from pathlib import Path

import pytest

from uki.eval.guard import Decision
from uki.runtime.adapters import AdapterStore, BaseSpec, make_header
from uki.runtime.checkpoint import REQUIRED_HASHES, CheckpointStore, TrainState
from uki.runtime.thermal import ANDROID, IOS, GovernorState, observe

KEY, BASE = b"k" * 32, BaseSpec("m", "rev", "tok", "q4")
H = {k: k[0] for k in REQUIRED_HASHES}


def _put(st: AdapterStore, aid: str) -> None:
    st.put(make_header(aid, BASE, rank=4, alpha=8.0, targets=("q",), night_index=0, parent=None, dataset_hash="d",
                       config_hash="c", tokens_seen=1, seed=0, backend="ref"), b"w")  # fmt: skip


# --- pending adapters ----------------------------------------------------------------------------------------------
def test_pending_candidate_survives_applying_another_adapter(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    _put(st, "a1")
    _put(st, "a2")  # a second candidate, trained but not judged yet
    assert st.apply(Decision("accepted", scale=1.0), "a1", keep_pending=("a2",)) == "a1"
    assert st.load("a2")[1] == b"w"
    assert st.apply(Decision("accepted", scale=1.0), "a2") == "a2"


def test_unlisted_orphans_are_still_collected(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    for aid in ("a1", "old_rejected"):
        _put(st, aid)
    st.apply(Decision("accepted", scale=1.0), "a1")
    assert not (tmp_path / "old_rejected").exists()


def test_keep_pending_ids_are_validated(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    _put(st, "a1")
    with pytest.raises(ValueError, match="unsafe adapter id"):
        st.apply(Decision("accepted", scale=1.0), "a1", keep_pending=("../x",))


# --- NaN headroom --------------------------------------------------------------------------------------------------
def test_nan_headroom_is_unknown_and_throttles_like_a_hot_battery_reading() -> None:
    gs = GovernorState.start(ANDROID, "none", 0.0)
    _, d = observe(ANDROID, gs, "none", float("nan"), 1.0)
    assert d.duty == ANDROID.duty["moderate"]  # getThermalHeadroom() returns NaN when it cannot say: be careful


def test_missing_api_is_not_nan() -> None:
    gs = GovernorState.start(ANDROID, "none", 0.0)
    _, d = observe(ANDROID, gs, "none", None, 1.0)  # the profile says there is no headroom API: no penalty
    assert d.duty == 1.0


def test_ios_still_ignores_headroom_even_nan() -> None:
    _, d = observe(IOS, GovernorState.start(IOS, "nominal", 0.0), "nominal", float("nan"), 1.0)
    assert d.duty == 1.0


# --- required hashes -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("missing", REQUIRED_HASHES)
def test_save_refuses_a_state_without_a_required_hash(tmp_path: Path, missing: str) -> None:
    st = CheckpointStore(tmp_path)
    bad = {k: v for k, v in H.items() if k != missing}
    with pytest.raises(ValueError, match="required hash"):
        st.save(TrainState(1, 1, bad), {"w.bin": b"x"})
    with pytest.raises(ValueError, match="required hash"):
        st.save(TrainState(1, 1, {**H, missing: ""}), {"w.bin": b"x"})


@pytest.mark.parametrize("missing", REQUIRED_HASHES)
def test_load_refuses_empty_expectations(tmp_path: Path, missing: str) -> None:
    st = CheckpointStore(tmp_path)
    st.save(TrainState(1, 1, H), {"w.bin": b"x"})
    bad = {k: v for k, v in H.items() if k != missing}
    with pytest.raises(ValueError, match="required hash"):
        st.load_latest(bad)
    with pytest.raises(ValueError, match="required hash"):
        st.load_accepted(bad)


def test_complete_hashes_still_round_trip(tmp_path: Path) -> None:
    st = CheckpointStore(tmp_path)
    st.save(TrainState(1, 1, H), {"w.bin": b"x"})
    got = st.load_latest(H)
    assert got is not None and got[1] == {"w.bin": b"x"}
