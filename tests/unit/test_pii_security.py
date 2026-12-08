"""Regression tests for the security review (C1, C2, M1, M2)."""

import pytest

from uki.pii.detect import detect_spans
from uki.pii.scrub import ScrubContext, scrub

CTX = ScrubContext("user", salt=b"test-salt")
CARD = "4111111111111111"


def _gone(text: str, secret: str) -> None:
    out = scrub(text, CTX).text
    assert secret not in out.replace(" ", "").replace("-", "").replace("\n", ""), out


@pytest.mark.parametrize("tail", [" о да", " I think", " ok", " (Олег)", " l", " |", " O"])
def test_c1_trailing_homoglyph_word_does_not_hide_card(tail: str) -> None:
    _gone(f"карта {CARD}{tail}", CARD)
    _gone(f"карта 4111 1111 1111 1111{tail}", CARD)


@pytest.mark.parametrize("lead", ["о ", "I ", "l "])
def test_c1_leading_homoglyph(lead: str) -> None:
    _gone(f"{lead}{CARD}", CARD)


def test_c1_iin_with_trailing_word() -> None:
    import random

    from uki.synth.numbers import make_iin

    iin = make_iin(random.Random(1))
    for tail in (" ok", " о", " I"):
        _gone(f"ИИН {iin}{tail}", iin)


def test_c1_extra_digit_adjacent_still_found_by_window() -> None:
    _gone(f"{CARD}5", CARD)  # 17 digits glued: a valid card is hidden inside


@pytest.mark.parametrize("text", ["my password is hunter22", "мой пароль — это qwerty1", "pin: 123", "password:  x9",
                                  "пароль это Zz1!", "құпия сөз: ab12"])  # fmt: skip
def test_c2_password_variants(text: str) -> None:
    secret = text.replace("—", " ").split()[-1]
    out = scrub(text, CTX).text
    assert secret not in out
    assert "pass[" not in out  # never mask the word "word"


def test_c2_long_password_fully_masked() -> None:
    out = scrub("password: " + "A" * 70 + "TAILSECRET", CTX).text
    assert "TAILSECRET" not in out and "AAAA" not in out


@pytest.mark.parametrize("sep", ["\n", "\t", "/", "_", "—", "‎", "‏", "­", "⁣", "‮", "​"])
def test_m1_separators_and_format_chars(sep: str) -> None:
    spaced = sep.join(CARD[i : i + 4] for i in range(0, 16, 4))
    _gone(f"карта {spaced} спасибо", CARD)


def test_m1_arabic_indic_and_fullwidth_digits() -> None:
    arabic = "".join(chr(0x0660 + int(c)) for c in CARD)
    fullwidth = "".join(chr(0xFF10 + int(c)) for c in CARD)
    for variant in (arabic, fullwidth):
        out = scrub(f"карта {variant}", CTX).text
        assert variant not in out


def test_m2_iban_lowercase_and_dashes() -> None:
    import random

    from uki.synth.numbers import make_iban_kz

    iban = make_iban_kz(random.Random(3))
    for v in (iban.lower(), "-".join(iban[i : i + 4] for i in range(0, 20, 4))):
        out = scrub(f"счёт {v}", CTX).text
        assert v not in out, out


def test_m2_known_names_case_insensitive() -> None:
    ctx = ScrubContext("user", known_other_names=("Иван",), salt=b"s")
    for form in ("иван", "ИВАН", "Ивана"):
        assert form not in scrub(f"{form} пришёл", ctx).text


def test_m2_fullwidth_password_keyword_and_hex_secret() -> None:
    assert "hunter22" not in scrub("ｐａｓｓｗｏｒｄ: hunter22", CTX).text
    hexkey = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b"
    assert hexkey not in scrub(f"ключ {hexkey}", CTX).text


def test_salt_is_required() -> None:
    with pytest.raises(TypeError):
        ScrubContext("user")  # type: ignore[call-arg]


def test_no_false_positive_on_plain_numbers_regression() -> None:
    text = "В 2024 году цена была 15 000 тенге, заказ №12345678, встреча 12.05.2026 в 14:30 о да"
    assert scrub(text, CTX).text == text


@pytest.mark.parametrize("pw", ["ISKEoN3q4zeL", "iSrYiQbs9#V58$", "Это1234x", "isThis9!"])
def test_filler_word_never_eats_password_prefix(pw: str) -> None:
    out = scrub(f"құпия сөз: {pw}", CTX).text
    assert pw[:4] not in out and pw[-4:] not in out


@pytest.mark.parametrize("iban", ["KZ26 616G 8Z3X 4O00 16O8", "KZ71 742R EZQD 92I3 0256", "KZ26616G8Z3X4O0016O8"])
def test_iban_with_lookalike_letters_is_still_detected(iban: str) -> None:
    """Found by hypothesis: the homoglyph fold rewrote O/I inside a spaced IBAN and broke mod-97."""
    assert "iban" in [s.type for s in detect_spans(f"счёт {iban}.")]
