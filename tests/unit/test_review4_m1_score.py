"""Review 4: the licence axis of the base-model score is absolute, never min-max'd."""

from benchmarks.m1_score import _minmax, license_axis


def test_all_non_green_models_get_no_licence_credit() -> None:
    assert license_axis({"a": "yellow", "b": "red"}) == {"a": 0.0, "b": 0.0}


def test_green_gets_full_credit_even_when_alone() -> None:
    assert license_axis({"a": "green", "b": "yellow"}) == {"a": 1.0, "b": 0.0}


def test_minmax_of_a_constant_axis_is_neutral_not_a_win() -> None:
    assert _minmax({"a": 0.4, "b": 0.4}) == {"a": 0.5, "b": 0.5}
