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


# --- structural invariants over concatenations of valid numbers and words -----------------------------------------------
_WORDS = st.sampled_from(
    ["карта", "my", "IBAN", "тел.", "и", "thanks", "ok", "5000", "tenge", "ул. Абая 5", "-", "—", "\n", ".", ","]
)
_SEPARATORS = st.sampled_from([" ", "\n", "  ", " - ", ""])


def _planted(seed: int, kind: str) -> str:
    rng = random.Random(seed)
    return {"card": make_card, "iin": make_iin, "iban": make_iban_kz, "phone": make_phone_kz}[kind](rng)


_PIECE = st.one_of(
    _WORDS,
    st.builds(_planted, st.integers(0, 10**6), st.sampled_from(["card", "iin", "iban", "phone"])),
)


@given(st.lists(_PIECE, min_size=1, max_size=10), _SEPARATORS)
@settings(max_examples=400, deadline=None)
def test_spans_are_sorted_disjoint_and_in_range(pieces: list[str], sep: str) -> None:
    text = sep.join(pieces)
    spans = detect_spans(text)
    for a, b in zip(spans, spans[1:], strict=False):
        assert a.end <= b.start
    assert all(0 <= s.start < s.end <= len(text) for s in spans)


@given(st.lists(_PIECE, min_size=1, max_size=10), _SEPARATORS)
@settings(max_examples=400, deadline=None)
def test_no_valid_number_survives_scrub_whatever_it_is_glued_to(pieces: list[str], sep: str) -> None:
    """Neighbouring numbers, words and separators must never hide a card / IIN / IBAN / phone from the scrubber."""
    text = sep.join(pieces)
    out = scrub(text, ScrubContext(author_role="user", salt=b"t")).text
    left = [s.type for s in detect_spans(out) if s.type in {"card", "iin", "iban", "phone"}]
    assert not left, (text, out, left)
