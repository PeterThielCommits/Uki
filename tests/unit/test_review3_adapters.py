"""Review 3: AdapterStore.apply promotes only on an explicit, consistent accept; no duplicate history; id regex."""

from pathlib import Path

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.eval.guard import Decision
from uki.runtime.adapters import AdapterStore, BaseSpec, make_header

KEY = b"k" * 32
BASE = BaseSpec("m", "rev", "tok", "q4")


def _put(st: AdapterStore, aid: str) -> None:
    st.put(make_header(aid, BASE, rank=4, alpha=8.0, targets=("q",), night_index=0, parent=None, dataset_hash="d",
                       config_hash="c", tokens_seen=1, seed=0, backend="ref"), b"w")  # fmt: skip


def _store(tmp_path: Path, *ids: str) -> AdapterStore:
    st = AdapterStore(tmp_path, KEY, BASE)
    for aid in ids:
        _put(st, aid)
    return st


@pytest.mark.parametrize(
    "dec",
    [
        Decision("rejected"),  # type: ignore[arg-type]  # not one of the literals (deserialised / typo)
        Decision("Rolled_Back"),  # type: ignore[arg-type]
        Decision("accepted", reason=ErrorCode.E_GUARD_FAILED_LEAK),
        Decision("accepted_scaled", scale=None),
        Decision("accepted_scaled", scale=float("nan")),
        Decision("accepted", scale=0.0),
    ],
)
def test_inconsistent_decision_is_refused_and_pointer_untouched(tmp_path: Path, dec: Decision) -> None:
    st = _store(tmp_path, "cand1")
    with pytest.raises(UkiError) as e:
        st.apply(dec, "cand1")
    assert e.value.code is ErrorCode.E_SCHEMA_INVALID
    assert st.current() is None


def test_valid_decisions_still_promote(tmp_path: Path) -> None:
    st = _store(tmp_path, "a1")
    assert st.apply(Decision("accepted", scale=1.0), "a1") == "a1"
    _put(st, "a2")  # nightly flow: put the candidate, then apply the Guard decision
    assert st.apply(Decision("accepted_scaled", scale=0.5), "a2") == "a2"
    assert st.apply(Decision("rolled_back", reason=ErrorCode.E_GUARD_FAILED_GENERAL), "a1") == "a2"
    loaded = st.load_current()
    assert loaded is not None and loaded[2] == 0.5


def test_reapplying_an_adapter_in_history_does_not_duplicate(tmp_path: Path) -> None:
    st = _store(tmp_path, "a1")
    st.apply(Decision("accepted"), "a1")
    _put(st, "a2")
    st.apply(Decision("accepted"), "a2")
    st.apply(Decision("accepted_scaled", scale=0.5), "a1")
    assert st.accepted_history() == ("a2", "a1")
    loaded = st.load_current()
    assert loaded is not None and loaded[0].adapter_id == "a1" and loaded[2] == 0.5


def test_adapter_id_with_trailing_newline_is_unsafe(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    with pytest.raises(ValueError):
        st.load("a1\n")
