"""ADR-0014 addendum: the calibrated budget survives to the next night, fail-safe on any doubt."""

import json
from pathlib import Path

import pytest

from uki.runtime.budgetstore import load_budget, save_budget
from uki.runtime.thermal import IOS, GovernorState


def test_round_trip_feeds_the_next_night(tmp_path: Path) -> None:
    f = tmp_path / "budget.json"
    save_budget(f, "d1", 180.0)
    carried = load_budget(f, "d1")
    assert carried == 180.0
    gs = GovernorState.start(IOS, "nominal", 0.0, carried_budget_s=carried)
    assert gs.budget(IOS) == 180.0 and not gs.calibrated  # a carried budget is not tonight's measurement


@pytest.mark.parametrize(
    "content",
    ["", "{", "[]", '{"v": 1, "device_id": "d1"}', '{"v": 2, "device_id": "d1", "budget_s": 100}',
     '{"v": 1, "device_id": "d2", "budget_s": 100}', '{"v": 1, "device_id": "d1", "budget_s": -1}',
     '{"v": 1, "device_id": "d1", "budget_s": true}', '{"v": 1, "device_id": "d1", "budget_s": NaN}',
     '{"v": 1, "device_id": "d1", "budget_s": 1e9}', '{"v": 1, "device_id": "d1", "budget_s": 100, "x": 1}'],
)  # fmt: skip
def test_any_doubt_starts_uncalibrated(tmp_path: Path, content: str) -> None:
    f = tmp_path / "budget.json"
    f.write_text(content, encoding="utf-8")
    assert load_budget(f, "d1") is None
    assert load_budget(tmp_path / "missing.json", "d1") is None


def test_symlink_and_oversize_are_refused(tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    real.write_text(json.dumps({"v": 1, "device_id": "d1", "budget_s": 100.0}), encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    assert load_budget(link, "d1") is None
    big = tmp_path / "big.json"
    big.write_text(" " * 5000, encoding="utf-8")
    assert load_budget(big, "d1") is None


def test_save_validates(tmp_path: Path) -> None:
    for dev, b in (("D1", 10.0), ("d1", 0.0), ("d1", float("inf")), ("d1", True)):
        with pytest.raises(ValueError):
            save_budget(tmp_path / "b.json", dev, b)
