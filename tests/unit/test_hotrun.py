"""One definition of a "hot run" shared by the governor (online) and the Gate 2 analyzer (offline) — ADR-0014."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from uki.runtime.hotrun import HotRun, longest_hot_run_s


def test_offline_merges_short_cool_dips_and_splits_long_ones() -> None:
    iv = [(0, 300, True), (300, 330, False), (330, 600, True)]  # 30 s dip < 300 s break: one run
    assert longest_hot_run_s(iv, cool_break_s=300) == 600
    iv = [(0, 300, True), (300, 900, False), (900, 1000, True)]  # 600 s of real cooling: two runs
    assert longest_hot_run_s(iv, cool_break_s=300) == 300


def test_zero_break_never_splits_contiguous_heat() -> None:
    assert longest_hot_run_s([(0, 30, True), (30, 60, True)], cool_break_s=0) == 60
    assert longest_hot_run_s([(0, 30, True), (30, 60, False), (60, 90, True)], cool_break_s=0) == 30


def test_no_heat_is_zero_and_bad_break_rejected() -> None:
    assert longest_hot_run_s([(0, 30, False)], cool_break_s=10) == 0
    with pytest.raises(ValueError):
        longest_hot_run_s([], cool_break_s=-1)


def test_online_tracker_follows_the_same_rule() -> None:
    hr = HotRun.start()
    for t in range(0, 301, 30):
        hr = hr.update(True, float(t))
    assert hr.run_s(300.0) == 300
    hr = hr.update(False, 330.0).update(True, 360.0)  # short dip: same run
    assert hr.run_s(360.0) == 360
    hr = hr.update(False, 400.0).update(True, 1000.0, cool_break_s=300)  # long cooling: new run
    assert hr.run_s(1000.0) == 0


@given(st.lists(st.booleans(), min_size=1, max_size=80), st.sampled_from([0.0, 30.0, 120.0, 300.0]))
def test_online_never_exceeds_offline(hots: list[bool], brk: float) -> None:
    """Online sees points, offline sees intervals: online run ≤ offline run (offline adds the last cadence)."""
    iv = [(30.0 * i, 30.0 * (i + 1), h) for i, h in enumerate(hots)]
    hr, best = HotRun.start(), 0.0
    for a, _, h in iv:
        hr = hr.update(h, a, cool_break_s=brk)
        best = max(best, hr.run_s(a))
    assert best <= longest_hot_run_s(iv, cool_break_s=brk)
