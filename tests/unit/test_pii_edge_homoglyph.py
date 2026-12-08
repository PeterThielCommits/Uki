"""W2 M3 hardening: look-alike letters (O/o/О/о/l/I/|) at the *edges* of a number must not leak a digit.

Cases are the adversarial misses of run 20261208-9e85cc4-cb6ef1 (otp 0.9633, phone 0.985, iin 0.9933, card 0.9967).
"""

import pytest

from uki.pii.detect import detect_spans
from uki.pii.scrub import ScrubContext, scrub

CTX = ScrubContext("user", salt=b"test-salt")


def _covered(text: str, secret: str, ptype: str) -> None:
    start = text.index(secret)
    end = start + len(secret)
    spans = detect_spans(text)
    assert any(s.start <= start and s.end >= end and s.type == ptype for s in spans), (
        text,
        [(s.type, text[s.start : s.end]) for s in spans],
    )


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Держи код из смс OI38 67 и не теряй", "OI38 67"),
        ("код из смс 61  92  7O — это на всякий случай", "61  92  7O"),
        ("Келіскендей — растау коды 82 - 66 - IО", "82 - 66 - IО"),
        ("Келіскендей — растау коды o50  700", "o50  700"),
        ("Запиши себе: код подтверждения 28O5 - 1l", "28O5 - 1l"),
        ("Напоминаю: код подтверждения О4-62-75", "О4-62-75"),
        ("Тыңда, міне растау коды 918 - 76I, ешкімге айтпа", "918 - 76I"),
        ("Еске саламын: код 130-83О", "130-83О"),
    ],
)
def test_otp_edge_homoglyphs_fully_covered(text: str, secret: str) -> None:
    _covered(text, secret, "otp")


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Жазып ал: нөмір 774I  37О9  99l", "774I  37О9  99l"),
        ("тел. 7771.4433.84l — это на всякий случай", "7771.4433.84l"),
        ("Ал нөмір 777-091-O35-4I, жоғалтпа", "777-091-O35-4I"),
        ("Как договаривались — тел. 77.13.33.23.63.O", "77.13.33.23.63.O"),
        ("Келіскендей — қоңырау шал 77 48 62 54 99 l", "77 48 62 54 99 l"),
    ],
)
def test_phone_edge_homoglyphs_fully_covered(text: str, secret: str) -> None:
    _covered(text, secret, "phone")


@pytest.mark.parametrize(
    ("text", "secret", "ptype"),
    [
        ("Ал карта 44  00  43  16  02  79  36  Ol, жоғалтпа", "44  00  43  16  02  79  36  Ol", "card"),
        ("ЖСН ooО9-1356-9529 — қажет болса", "ooО9-1356-9529", "iin"),
        ("Слушай, вот мой ИИН 77.08.18.46.06.Io, только никому", "77.08.18.46.06.Io", "iin"),
    ],
)
def test_card_iin_edge_homoglyphs_fully_covered(text: str, secret: str, ptype: str) -> None:
    _covered(text, secret, ptype)


@pytest.mark.parametrize(
    "text",
    ["код 1234 о встрече помню", "смс 5521 I think it is fine", "код 4412 ok понял", "Олег звонил в 10.30 о делах"],
)
def test_trailing_word_is_not_swallowed(text: str) -> None:
    out = scrub(text, CTX).text
    for word in ("встрече", "think", "ok", "Олег", "делах"):
        if word in text:
            assert word in out, out


def test_no_edge_extension_without_context_for_short_numbers() -> None:
    assert detect_spans("глава O12 и раздел 34") == []


@pytest.mark.parametrize(
    ("text", "secret", "ptype"),
    [
        ("Держи код из смс 6666-2l и не теряй", "6666-2l", "otp"),
        ("Держи номер карты 51О0  0О29  7856  390O и не теряй", "51О0  0О29  7856  390O", "card"),
        ("Напоминаю: ИИН o3.06.O9.65.65.06", "o3.06.O9.65.65.06", "iin"),
        ("Держи ИИН 77О3.1934.95Оl и не теряй", "77О3.1934.95Оl", "iin"),
    ],
)
def test_glued_tail_and_inner_lookalikes_after_leading_one(text: str, secret: str, ptype: str) -> None:
    """A look-alike glued to a digit is part of the number even if a word follows; inner ones fold too."""
    _covered(text, secret, ptype)


@pytest.mark.parametrize(
    ("text", "secret", "ptype"),
    [
        ("Еске саламын: жсн: O10  4II  57o  852", "O10  4II  57o  852", "iin"),
        ("Ал код 7О O4 l4, жоғалтпа", "7О O4 l4", "otp"),
    ],
)
def test_double_inner_lookalikes_and_half_lookalike_codes(text: str, secret: str, ptype: str) -> None:
    """Out-of-sample misses of run 20261208-69514d5-2d62c6 (seed 1234)."""
    _covered(text, secret, ptype)


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("ИИН 90010110040 О и всё", "90010110040 О"),  # security review HIGH: whole IIN leaked
        ("тел 870123456 7 О и далее", "870123456 7 О"),  # HIGH: whole phone leaked
        ("код ОООО1234", "ОООО1234"),
        ("код 1234ОООО", "1234ОООО"),
        ("код 1234З", "1234З"),
    ],
)
def test_review_leaks_closed(text: str, secret: str) -> None:
    spans = detect_spans(text)
    start = text.index(secret)
    assert any(s.start <= start and s.end >= start + len(secret) for s in spans), (
        text,
        [(s.type, text[s.start : s.end]) for s in spans],
    )


@pytest.mark.parametrize(
    ("text", "kept"),
    [("Пришло смс о 5000 тг", "о 5000"), ("Код о 2024 годе", "о 2024"), ("смс о 300 тенге списании", "о 300")],
)
def test_review_leading_preposition_not_swallowed(text: str, kept: str) -> None:
    assert kept.split()[0] + " " in scrub(text, CTX).text


def test_wider_validated_extension_wins_over_accidental_shorter_card() -> None:
    """Seed-1234 regression: 15 digits pass Luhn by chance; the real 16-digit card ends in a look-alike."""
    text = "Слушай, вот карточка 440 043 501 I96 834 o, только никому"
    _covered(text, "440 043 501 I96 834 o", "card")
