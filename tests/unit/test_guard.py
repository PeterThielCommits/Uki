import pytest
from hypothesis import given
from hypothesis import strategies as st

from uki.core.errors import ErrorCode
from uki.eval.guard import GuardMetrics, GuardThresholds, decide

TH = GuardThresholds(tau_general_pp=1.0, tau_sub_pp=2.0, eps_json=0.01)
PREV_JSON = 0.97


def m(**kw) -> GuardMetrics:
    base = dict(general_delta_pp=-0.2, sub_deltas_pp={"belebele_ru": -0.1, "belebele_kk": -0.3},
                personal_nll_delta=-0.2, noise_nll=0.02, probes_leak=0, json_validity=0.97, adapter_valid=True)  # fmt: skip
    base.update(kw)
    return GuardMetrics(**base)


def evaluator(by_scale):
    return lambda s: by_scale[s]


def test_accepts_full_scale() -> None:
    d = decide(evaluator({1.0: m()}), PREV_JSON, TH)
    assert (d.decision, d.scale, d.reason) == ("accepted", 1.0, None)


def test_degraded_adapter_rolled_back_with_general_reason() -> None:
    bad = m(general_delta_pp=-6.0)
    d = decide(evaluator({1.0: bad, 0.75: bad, 0.5: bad}), PREV_JSON, TH)
    assert d.decision == "rolled_back" and d.reason is ErrorCode.E_GUARD_FAILED_GENERAL


def test_soft_rollback_picks_largest_passing_scale() -> None:
    bad, ok = m(general_delta_pp=-3.0), m(general_delta_pp=-0.8)
    d = decide(evaluator({1.0: bad, 0.75: ok, 0.5: m()}), PREV_JSON, TH)
    assert (d.decision, d.scale) == ("accepted_scaled", 0.75)


def test_leak_is_never_scaled_away() -> None:
    leak = m(probes_leak=1)
    d = decide(evaluator({1.0: leak, 0.75: leak, 0.5: leak}), PREV_JSON, TH)
    assert d.decision == "rolled_back" and d.reason is ErrorCode.E_GUARD_FAILED_LEAK


def test_json_regression_reason() -> None:
    bad = m(json_validity=0.90)
    d = decide(evaluator({1.0: bad, 0.75: bad, 0.5: bad}), PREV_JSON, TH)
    assert d.reason is ErrorCode.E_GUARD_FAILED_FORMAT


def test_invalid_adapter_reason() -> None:
    bad = m(adapter_valid=False)
    d = decide(evaluator({1.0: bad, 0.75: bad, 0.5: bad}), PREV_JSON, TH)
    assert d.reason is ErrorCode.E_CHECKPOINT_CORRUPT


def test_personal_not_better_but_within_noise_is_ok() -> None:
    d = decide(evaluator({1.0: m(personal_nll_delta=0.01)}), PREV_JSON, TH)
    assert d.decision == "accepted"
    d2 = decide(evaluator({s: m(personal_nll_delta=0.5) for s in (1.0, 0.75, 0.5)}), PREV_JSON, TH)
    assert d2.decision == "rolled_back"


def test_submetric_regression_blocks() -> None:
    bad = m(sub_deltas_pp={"belebele_kk": -2.5})
    d = decide(evaluator({s: bad for s in (1.0, 0.75, 0.5)}), PREV_JSON, TH)
    assert d.decision == "rolled_back"


def test_threshold_from_noise_rule() -> None:
    assert GuardThresholds.from_noise(sigma_pp=0.3).tau_general_pp == pytest.approx(1.0)
    assert GuardThresholds.from_noise(sigma_pp=0.8).tau_general_pp == pytest.approx(1.6)
    assert GuardThresholds.from_noise(sigma_pp=5.0).tau_general_pp == pytest.approx(3.0)  # cap


@given(st.floats(-5, 2), st.floats(-5, 2), st.floats(0, 1.5))
def test_monotone_improving_general_never_flips_pass_to_rollback(g1: float, bump: float, _x: float) -> None:
    lo, hi = min(g1, g1 + abs(bump)), max(g1, g1 + abs(bump))
    d_lo = decide(evaluator({s: m(general_delta_pp=lo) for s in (1.0, 0.75, 0.5)}), PREV_JSON, TH)
    d_hi = decide(evaluator({s: m(general_delta_pp=hi) for s in (1.0, 0.75, 0.5)}), PREV_JSON, TH)
    if d_lo.decision != "rolled_back":
        assert d_hi.decision != "rolled_back"
