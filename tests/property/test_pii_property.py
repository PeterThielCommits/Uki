import random
import time

from hypothesis import given, settings
from hypothesis import strategies as st

from uki.pii.detect import detect_spans
from uki.pii.scrub import ScrubContext, scrub
from uki.synth.numbers import make_card, make_iban_kz, make_iin, make_phone_kz

SEPS = st.sampled_from([" ", "-", ".", "", "  "])


def _sep(value: str, sep: str, group: int) -> str:
    return sep.join(value[i : i + group] for i in range(0, len(value), group))


@given(st.integers(0, 2**32), SEPS, st.sampled_from([4, 3]))
@settings(max_examples=300, deadline=None)
def test_any_valid_card_detected_with_any_separator(seed: int, sep: str, group: int) -> None:
    card = _sep(make_card(random.Random(seed)), sep, group)
    text = f"карта {card} спасибо"
    covered = [s for s in detect_spans(text) if s.type == "card"]
    assert covered


@given(st.integers(0, 2**32), SEPS)
@settings(max_examples=300, deadline=None)
def test_any_valid_iin_detected(seed: int, sep: str) -> None:
    iin = _sep(make_iin(random.Random(seed)), sep, 6)
    assert "iin" in [s.type for s in detect_spans(f"ЖСН: {iin}")]


@given(st.integers(0, 2**32))
@settings(max_examples=200, deadline=None)
def test_any_valid_iban_detected(seed: int) -> None:
    iban = make_iban_kz(random.Random(seed))
    assert "iban" in [s.type for s in detect_spans(f"счёт {_sep(iban, ' ', 4)}.")]


@given(st.integers(0, 2**32))
@settings(max_examples=200, deadline=None)
def test_any_phone_detected(seed: int) -> None:
    phone = make_phone_kz(random.Random(seed))
    assert "phone" in [s.type for s in detect_spans(f"мой номер {phone}")]


@given(st.text(max_size=300))
@settings(max_examples=300, deadline=None)
def test_scrub_is_idempotent_and_total(text: str) -> None:
    ctx = ScrubContext(salt=b"t", author_role="other", known_other_names=("Айгерим", "Ержан"))
    once = scrub(text, ctx)
    twice = scrub(once.text, ctx)
    assert twice.text == once.text


def test_redos_resistance() -> None:
    nasty = ["1 " * 50_000, "a-" * 50_000, "пароль " * 15_000, "sk-" + "a" * 100_000, "@" * 100_000, ("1." * 40_000)]
    for text in nasty:
        t = time.perf_counter()
        detect_spans(text)
        assert time.perf_counter() - t < 2.0
