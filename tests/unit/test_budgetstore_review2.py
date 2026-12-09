"""Review M5: the budget store is fail-safe on every input; callers' own errors are loud."""

from pathlib import Path

import pytest

from uki.runtime.budgetstore import load_budget


@pytest.mark.parametrize("content", ['{"v": 1, "device_id": "d1", "budget_s": 1' + "0" * 400 + "}",
                                     '{"v": true, "device_id": "d1", "budget_s": 100}',
                                     '{"v": 1.0, "device_id": "d1", "budget_s": 100}'])  # fmt: skip
def test_overflow_and_bool_version_start_uncalibrated(tmp_path: Path, content: str) -> None:
    f = tmp_path / "b.json"
    f.write_text(content, encoding="utf-8")
    assert load_budget(f, "d1") is None


def test_bad_caller_device_id_is_a_programming_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_budget(tmp_path / "b.json", "Bad Id")
