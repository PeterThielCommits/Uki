"""Numbers dictated in words and typed in Latin (keyboard translit / Kazakh Latin-2021) are PII like their Cyrillic
originals (I-9). Before the fix a phone or a code spelled 'vosem sem nol ...' passed the detector untouched."""

import pytest

from uki.pii.detect import detect_spans
from uki.pii.numwords import number_words


def _types(text: str) -> set[str]:
    return {t for s in detect_spans(text) for t in s.types}


@pytest.mark.parametrize(
    "text",
    [
        "moy nomer vosem sem nol odin dva tri chetyre pyat shest sem vosem",
        "pozvoni: vosem semsot sem sto dvadtsat tri sorok pyat shestdesyat sem",
        "menin nomirim segiz jeti nol bir eki ush tort bes alty jeti segiz",
        "nomirim segiz zheti nol bir eki ush tort bes alty zheti segiz",
        "nömırım segız jetı nöl bır ekı üş tört bes alty jetı segız",
    ],
)
def test_translit_phone_in_words_is_detected(text: str) -> None:
    assert "phone" in _types(text), detect_spans(text)


def test_translit_code_in_words_is_detected() -> None:
    assert _types("kod podtverzhdeniya: odin dva tri chetyre pyat shest")


@pytest.mark.parametrize(
    ("text", "digits"),
    [("semsot odin", ["701"]), ("jeti juz bir", ["701"]), ("toghyz", ["9"]), ("kyryk bes", ["45"]),
     ("devyanosto devyat", ["99"])],
)  # fmt: skip
def test_translit_composite_numerals(text: str, digits: list[str]) -> None:
    assert [n.digits for n in number_words(text)] == digits


def test_ordinary_latin_text_is_not_pii() -> None:
    assert not detect_spans("Tri bes alty sem: the band played a set at the tort reform rally.")


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("parol: Qwerty12345!", "password", "Qwerty12345!"),
        ("moy parol ot kaspi: Qwerty12345!", "password", "Qwerty12345!"),
        ("parol ot pochty Zx81kLmq", "password", "Zx81kLmq"),
        ("parol dlya banka Zx81kLmq", "password", "Zx81kLmq"),
        ("qupia soz: Alma2026!", "password", "Alma2026!"),
        ("kupia sozi: Alma2026!", "password", "Alma2026!"),
        ("pin kod 4821", "password", "4821"),
        ("kod: 482913", "otp", "482913"),
        ("kod podtverzhdeniya: 482913", "otp", "482913"),
        ("rastau kody: 482913", "otp", "482913"),
        ("482913 nikomu ne soobschayte", "otp", "482913"),
        ("pasport N12345678", "passport", "12345678"),
        ("sekretnaya fraza: korova luna stol okno", "password", "korova luna stol okno"),
    ],
)  # fmt: skip
def test_secret_context_words_in_translit(text: str, kind: str, value: str) -> None:
    """The secret itself is covered by a span of its type (not merely some span of that type nearby)."""
    a = text.index(value)
    b = a + len(value)
    assert any(s.start <= a and s.end >= b and kind in s.types for s in detect_spans(text)), detect_spans(text)


# (A password key followed by any token removes that token, in Cyrillic and English too: over-removal is the
# accepted cost of the detector, so "parol i otzyv" is not a negative example.)
@pytest.mark.parametrize("text", ["kod Hammurabi byl napisan davno", "otkroy kodeks", "jeti kun boyi demalys"])
def test_context_word_without_a_secret_is_not_pii(text: str) -> None:
    assert not detect_spans(text)
