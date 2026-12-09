"""Review 3: fold gaps — Unicode dashes, combining marks, number words, wide spacing, IIN with letter O."""

from __future__ import annotations

import pytest

from uki.pii.fold import fold_for_detection
from uki.pii.scrub import ScrubContext, scrub

CTX = ScrubContext(author_role="other", salt=b"s" * 16)
DASHES = ["‐", "‑", "‒", "−"]


def _digits_left(text: str) -> bool:
    return any(c.isdigit() for c in scrub(text, CTX).text)


@pytest.mark.parametrize("d", DASHES)
@pytest.mark.parametrize(
    "tpl",
    [
        "карта 4400{d}4301{d}2345{d}6789",
        "тел +7{d}701{d}234{d}56{d}78",
        "ИИН 900101{d}300007",
        "IBAN KZ86{d}125K{d}ZT50{d}0410{d}0100",
    ],
)
def test_unicode_dash_separators(tpl: str, d: str) -> None:
    text = tpl.format(d=d)
    assert not _digits_left(text), scrub(text, CTX).text


@pytest.mark.parametrize(
    "text",
    [
        "тел " + "".join(c + "️⃣" for c in "87012345678"),
        "тел " + "".join(c + "⃣" for c in "87012345678"),
        "карта " + "".join(c + "̶" for c in "4400430123456789"),
        "карта " + "".join(c + "͏" for c in "4400430123456789"),
    ],
)
def test_combining_marks_inside_numbers(text: str) -> None:
    assert not _digits_left(text), scrub(text, CTX).text


def test_marks_of_the_last_digit_are_inside_the_span() -> None:
    text = "тел " + "".join(c + "\ufe0f\u20e3" for c in "87012345678")
    assert scrub(text, CTX).text == "тел [PHONE]"


def test_combining_marks_outside_numbers_are_kept_in_fold() -> None:
    assert "́" in fold_for_detection("за́мок").folded


@pytest.mark.parametrize(
    "text",
    [
        "мой номер восемь семьсот один двести тридцать четыре пятьдесят шесть семьдесят восемь",
        "нөмірім сегіз жеті жүз бір екі жүз отыз төрт елу алты жетпіс сегіз",
        "мой номер восемь, семь, ноль, один, два, три, четыре, пять, шесть, семь, восемь",
    ],
)
def test_phone_in_number_words(text: str) -> None:
    out = scrub(text, CTX)
    assert out.counts.get("phone") == 1, out.text


@pytest.mark.parametrize("text", ["карта 4400    4301    2345    6789", "тел 8    701    234    56    78"])
def test_wide_spacing(text: str) -> None:
    assert not _digits_left(text), scrub(text, CTX).text


@pytest.mark.parametrize("text", ["ИИН 9OO1O13OOOO7", "ИИН 9001О13ОООО7", "мой иин 9ОО1О13ОООО7"])
def test_iin_with_letter_o_for_zero(text: str) -> None:
    out = scrub(text, CTX)
    assert out.counts.get("iin") == 1, out.text


def test_number_word_fold_maps_back_to_whole_words() -> None:
    view = fold_for_detection("код двести тридцать четыре")
    assert "234" in view.folded
    i = view.folded.index("234")
    assert view.to_original(i, i + 3) == (4, len("код двести тридцать четыре"))
