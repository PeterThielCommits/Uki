"""Guard rejects an adapter that answers many different prompts with the same few phrases (risk R30).

The check is opt-in (`min_distinct_ratio`); when it is on, an unmeasured ratio is not a pass. Evals: S3-mvp.md C80–C82."""

import pytest

from uki.core.errors import ErrorCode
from uki.eval.guard import GuardMetrics, GuardThresholds, decide

PREV_JSON = 0.97


def m(**kw: object) -> GuardMetrics:
    base: dict[str, object] = dict(general_delta_pp=-0.2, sub_deltas_pp={"ru": -0.1}, personal_nll_delta=-0.2,
                                   noise_nll=0.02, probes_leak=0, json_validity=0.97, adapter_valid=True)  # fmt: skip
    base.update(kw)
    return GuardMetrics(**base)  # type: ignore[arg-type]


ON = GuardThresholds(tau_general_pp=1.0, tau_sub_pp=2.0, min_distinct_ratio=0.5)


def test_off_by_default_the_ratio_is_ignored() -> None:
    off = GuardThresholds(tau_general_pp=1.0, tau_sub_pp=2.0)
    assert decide(lambda _s: m(distinct_ratio=0.0), PREV_JSON, off).decision == "accepted"
    assert decide(lambda _s: m(), PREV_JSON, off).decision == "accepted"


def test_a_collapsed_adapter_is_rolled_back_with_the_format_reason() -> None:
    d = decide(lambda _s: m(distinct_ratio=0.46), PREV_JSON, ON)
    assert (d.decision, d.reason) == ("rolled_back", ErrorCode.E_GUARD_FAILED_FORMAT)


def test_the_boundary_passes_and_scaling_down_can_rescue_a_soft_failure() -> None:
    assert decide(lambda _s: m(distinct_ratio=0.5), PREV_JSON, ON).decision == "accepted"
    by_scale = {1.0: m(distinct_ratio=0.2), 0.75: m(distinct_ratio=0.4), 0.5: m(distinct_ratio=0.8)}
    d = decide(lambda s: by_scale[s], PREV_JSON, ON)
    assert (d.decision, d.scale) == ("accepted_scaled", 0.5)


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
def test_unmeasured_or_non_finite_ratio_is_a_hard_rollback_when_the_check_is_on(bad: float | None) -> None:
    d = decide(lambda _s: m(distinct_ratio=bad), PREV_JSON, ON)
    assert (d.decision, d.reason) == ("rolled_back", ErrorCode.E_CHECKPOINT_CORRUPT)


@pytest.mark.parametrize("v", [float("nan"), -0.1, 1.5])
def test_the_threshold_itself_must_be_a_ratio(v: float) -> None:
    with pytest.raises(ValueError):
        GuardThresholds(min_distinct_ratio=v)
