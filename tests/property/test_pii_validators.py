import random

from hypothesis import given, settings
from hypothesis import strategies as st

from uki.pii.validators import iban_ok, iin_ok, luhn_ok
from uki.synth.numbers import make_card, make_iban_kz, make_iin


@given(st.integers(min_value=0, max_value=2**32))
@settings(max_examples=300)
def test_generated_cards_are_luhn_valid(seed: int) -> None:
    card = make_card(random.Random(seed))
    assert 16 <= len(card) <= 16 and luhn_ok(card)


@given(st.integers(min_value=0, max_value=2**32))
@settings(max_examples=300)
def test_generated_iin_valid(seed: int) -> None:
    assert iin_ok(make_iin(random.Random(seed)))


@given(st.integers(min_value=0, max_value=2**32))
@settings(max_examples=300)
def test_generated_iban_valid(seed: int) -> None:
    iban = make_iban_kz(random.Random(seed))
    assert len(iban) == 20 and iban_ok(iban)


@given(st.integers(min_value=0, max_value=2**32), st.integers(min_value=0, max_value=15), st.integers(1, 9))
@settings(max_examples=300)
def test_single_digit_change_breaks_luhn(seed: int, pos: int, delta: int) -> None:
    card = make_card(random.Random(seed))
    changed = card[:pos] + str((int(card[pos]) + delta) % 10) + card[pos + 1 :]
    assert not luhn_ok(changed)


def test_known_values() -> None:
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")
    assert not luhn_ok("41111")
    assert iban_ok("GB82 WEST 1234 5698 7654 32")
    assert not iban_ok("KZ12345")
    assert not iin_ok("12345678901a")
    assert not iin_ok("991332300000")  # month 13
