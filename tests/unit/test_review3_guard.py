"""Review 3: a Guard metric that was never measured is not a pass (the defaults used to be the perfect values)."""

from __future__ import annotations

from typing import Any

import pytest

from uki.core.errors import ErrorCode
from uki.eval.guard import GuardMetrics, GuardThresholds, decide

TH = GuardThresholds()
FULL: dict[str, Any] = {"general_delta_pp": 0.0, "sub_deltas_pp": {}, "personal_nll_delta": -0.1, "noise_nll": 0.02,
                        "probes_leak": 0, "json_validity": 0.99, "adapter_valid": True}  # fmt: skip


def _without(field: str) -> GuardMetrics:
    return GuardMetrics(**{k: v for k, v in FULL.items() if k != field})


def test_only_general_delta_measured_is_rolled_back() -> None:
    calls: list[float] = []

    def evaluate(s: float) -> GuardMetrics:
        calls.append(s)
        return GuardMetrics(general_delta_pp=0.0)

    d = decide(evaluate, prev_json_validity=0.99, th=TH)
    assert d.decision == "rolled_back" and d.reason is ErrorCode.E_CHECKPOINT_CORRUPT
    assert calls == [1.0], "a missing measurement is hard: never retried at a smaller scale"


@pytest.mark.parametrize("field", ["sub_deltas_pp", "personal_nll_delta", "noise_nll", "probes_leak", "json_validity",
                                   "adapter_valid"])  # fmt: skip
def test_each_unmeasured_metric_is_a_rollback(field: str) -> None:
    d = decide(lambda _s: _without(field), prev_json_validity=0.99, th=TH)
    assert d.decision == "rolled_back" and d.reason is ErrorCode.E_CHECKPOINT_CORRUPT


def test_negative_leak_count_is_not_a_measurement() -> None:
    d = decide(lambda _s: GuardMetrics(**{**FULL, "probes_leak": -1}), prev_json_validity=0.99, th=TH)
    assert d.reason is ErrorCode.E_CHECKPOINT_CORRUPT


def test_fully_measured_clean_adapter_is_accepted() -> None:
    assert decide(lambda _s: GuardMetrics(**FULL), prev_json_validity=0.99, th=TH).decision == "accepted"


def test_explicit_empty_sub_suites_is_a_measurement() -> None:
    assert GuardMetrics(**FULL).sub_deltas_pp == {}
