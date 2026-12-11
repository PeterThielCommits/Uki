"""Gate 3 analyzer: pre-registered week-2 return, eligibility, n ≥ 100, Wilson CI, counts-only events."""

from __future__ import annotations

import json

import pytest

from uki.core.errors import UkiError
from uki.core.schema import is_valid
from uki.eval.gate3 import EVENTS, Event, analyze, parse_events


def tid(i: int) -> str:
    return f"t_{i:016x}"


def cohort(n: int, returned: int, observed: int = 20, nights: int = 0) -> tuple[list[Event], dict[str, int]]:
    ev: list[Event] = []
    for i in range(n):
        ev += [Event(tid(i), 0, "install"), Event(tid(i), 0, "open"), Event(tid(i), 1, "open")]
        if i < returned:
            ev.append(Event(tid(i), 9, "open"))
        if i < nights:
            ev.append(Event(tid(i), 2, "night_completed"))
    return ev, {tid(i): observed for i in range(n)}


def test_pass_at_exactly_forty_percent_of_one_hundred() -> None:
    r = analyze(*cohort(100, 40))
    assert r.recommendation == "PASS" and r.rate == 0.4 and r.eligible == 100
    assert r.ci95 is not None and r.ci95[0] < 0.4 < r.ci95[1] and r.borderline


def test_fail_just_below_threshold() -> None:
    assert analyze(*cohort(100, 39)).recommendation == "FAIL"


def test_fewer_than_one_hundred_eligible_is_not_measured_even_at_a_high_rate() -> None:
    r = analyze(*cohort(99, 90))
    assert r.recommendation == "NOT_MEASURED" and r.rate is not None and r.rate > 0.9


def test_testers_observed_for_less_than_two_weeks_are_not_eligible() -> None:
    ev, obs = cohort(150, 150)
    obs = {t: (13 if i < 60 else 20) for i, t in enumerate(sorted(obs))}
    r = analyze(ev, obs)
    assert r.eligible == 90 and r.recommendation == "NOT_MEASURED"


def test_only_days_seven_to_thirteen_count_as_coming_back() -> None:
    ev, obs = cohort(100, 0)
    ev += [Event(tid(i), 6, "open") for i in range(50)] + [Event(tid(i), 14, "open") for i in range(50, 100)]
    assert analyze(ev, obs).returned_week2 == 0
    ev += [Event(tid(0), 7, "open"), Event(tid(1), 13, "open")]
    assert analyze(ev, obs).returned_week2 == 2


def test_other_events_do_not_count_as_a_return() -> None:
    ev, obs = cohort(100, 0)
    ev += [Event(tid(i), 9, "night_completed") for i in range(100)]  # background night is not the user coming back
    assert analyze(ev, obs).returned_week2 == 0


def test_no_install_no_eligibility_and_empty_log() -> None:
    assert analyze([], {}).recommendation == "NOT_MEASURED"
    r = analyze([Event(tid(1), 9, "open")], {tid(1): 30})
    assert r.eligible == 0 and r.rate is None


def test_curve_funnel_and_exploratory_segments() -> None:
    r = analyze(*cohort(120, 60, nights=30))
    assert r.curve[1] == 1.0 and r.curve[9] == 0.5 and r.curve[13] == 0.0
    assert r.funnel["install"] == 120 and r.funnel["night_completed"] == 30
    assert r.by_night["night_by_day7"] == (30, 30) and r.by_night["no_night_by_day7"] == (30, 90)


@pytest.mark.parametrize(
    "row",
    [
        {"tester": "Aigerim", "day": 1, "event": "open"},
        {"tester": tid(1), "day": -1, "event": "open"},
        {"tester": tid(1), "day": True, "event": "open"},
        {"tester": tid(1), "day": 1.5, "event": "open"},
        {"tester": tid(1), "day": 1, "event": "typed: привет"},
        {"tester": tid(1), "day": 1, "event": "open", "text": "x"},
        {"tester": tid(1) + "\n", "day": 1, "event": "open"},
    ],
)
def test_events_outside_the_counts_only_schema_are_refused(row: dict[str, object]) -> None:
    with pytest.raises(UkiError):
        parse_events([row])
    assert not is_valid("beta_event.v1", json.loads(json.dumps(row)))


def test_schema_and_parser_agree_on_valid_events() -> None:
    rows = [{"tester": tid(7), "day": d, "event": e} for d, e in enumerate(EVENTS)]
    assert all(is_valid("beta_event.v1", r) for r in rows)
    assert len(parse_events(rows)) == len(EVENTS)


def test_analysis_suite_is_registered() -> None:
    from uki import cli

    assert (cli.ROOT / "benchmarks" / cli.SUITES["gate3-analyze"]).is_file() and "gate3-analyze" in cli.ALL
