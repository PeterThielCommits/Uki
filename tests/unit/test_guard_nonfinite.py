"""The Guard publishes adapters: a metric that is not a number is not a pass (NaN compares False with everything)."""

from __future__ import annotations

import math

import pytest

from uki.core.errors import ErrorCode
from uki.eval.guard import GuardMetrics, GuardThresholds, decide

NAN, INF = math.nan, math.inf
TH = GuardThresholds(tau_general_pp=1.0, tau_sub_pp=2.0, eps_json=0.01)


def _ok(**kw: object) -> GuardMetrics:
    base: dict[str, object] = {
        "general_delta_pp": -0.2,
        "sub_deltas_pp": {"belebele_ru": -0.1},
        "personal_nll_delta": -0.2,
        "noise_nll": 0.02,
        "json_validity": 0.97,
        "probes_leak": 0,
        "adapter_valid": True,
    }
    base.update(kw)
    return GuardMetrics(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad",
    [
        {"general_delta_pp": NAN},
        {"general_delta_pp": INF},
        {"sub_deltas_pp": {"belebele_ru": NAN}},
        {"personal_nll_delta": NAN},
        {"noise_nll": NAN},
        {"json_validity": NAN},
    ],
)
def test_non_finite_metric_is_a_hard_rollback_at_every_scale(bad: dict[str, object]) -> None:
    calls: list[float] = []

    def evaluate(scale: float) -> GuardMetrics:
        calls.append(scale)
        return _ok(**bad)

    d = decide(evaluate, 0.97, TH)
    assert d.decision == "rolled_back" and d.reason is ErrorCode.E_CHECKPOINT_CORRUPT
    assert calls == [1.0], "a non-number must not be retried at smaller scales"


def test_finite_metrics_still_accept() -> None:
    assert decide(lambda s: _ok(), 0.97, TH).decision == "accepted"


@pytest.mark.parametrize("prev", [NAN, INF, -INF])
def test_non_finite_previous_json_validity_is_rejected(prev: float) -> None:
    with pytest.raises(ValueError):
        decide(lambda s: _ok(), prev, TH)


@pytest.mark.parametrize(
    "kw", [{"tau_general_pp": NAN}, {"tau_sub_pp": NAN}, {"eps_json": NAN}, {"tau_general_pp": -1.0}]
)
def test_thresholds_must_be_finite_and_non_negative(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        GuardThresholds(**kw)


@pytest.mark.parametrize("sigma", [NAN, INF, -0.5])
def test_from_noise_rejects_nonsense_sigma(sigma: float) -> None:
    with pytest.raises(ValueError):
        GuardThresholds.from_noise(sigma)
