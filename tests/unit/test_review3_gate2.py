"""Review 3: Gate 2 measures the night from its start (t_s = 0), so unlogged time before the first sample counts."""

from __future__ import annotations

import copy
from typing import Any

from tests.unit.test_gate2 import CRIT, _night
from uki.eval import gate2 as g


def _shift(night: dict[str, Any], seconds: float) -> dict[str, Any]:
    out = copy.deepcopy(night)
    for s in out["samples"]:
        s["t_s"] += seconds
    return out


def _analyze(night: dict[str, Any]) -> g.NightResult:
    return g.analyze_night(night, CRIT, None, True)


def test_unlogged_head_of_the_night_is_a_sampling_gap_and_counts_as_duration() -> None:
    r = _analyze(_shift(_night(minutes=300), 3 * 3600))  # 3 h before the first sample, 300 min logged, 300 reported
    assert "sampling_gap" in r.failures and "duration" in r.failures
    assert r.duration_min == 480.0


def test_head_gap_boundary_matches_the_mid_night_gap_rule() -> None:
    assert "sampling_gap" not in _analyze(_shift(_night(), g.MAX_GAP_S)).failures
    assert "sampling_gap" in _analyze(_shift(_night(), g.MAX_GAP_S + 1)).failures


def test_night_starting_at_zero_is_unchanged() -> None:
    r = _analyze(_night(minutes=300))
    assert r.ok and r.duration_min == 300.0
