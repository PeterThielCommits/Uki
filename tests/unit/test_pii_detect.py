import pytest

from uki.pii.detect import detect_spans
from uki.pii.fold import fold_for_detection


def _types(text: str, **kw) -> list[str]:
    return [s.type for s in detect_spans(text, **kw)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("кидай на карту 4111 1111 1111 1111 пожалуйста", "card"),
        ("карта: 4111-1111-1111-1111", "card"),
        ("звони +7 701 123 45 67", "phone"),
        ("номер 8(701)123-45-67", "phone"),
        ("пиши на aigerim.k@example.org", "email"),
        ("IBAN KZ86125KZT5004100100", "iban"),
        ("пароль от почты: Qwerty!2024", "password"),
        ("поштаның құпия сөзі: Zxcv1234", "password"),
        ("вот ключ sk-abcdefghijklmnopqrstuvwxyz123456", "api_key"),
        ("AKIAIOSFODNN7EXAMPLE это ключ", "api_key"),
        ("код из смс 482913", "otp"),
        ("растау коды 5521", "otp"),
        ("мекенжай: Абай көшесі 15, пәтер 4", "address"),
    ],
)
def test_detects_each_type(text: str, expected: str | None) -> None:
    if expected is None:
        pytest.skip("covered by property tests with valid IIN")
    assert expected in _types(text)


def test_no_false_secrets_on_neutral_numbers() -> None:
    text = "В 2024 году цена была 15 000 тенге, заказ №12345678, встреча 12.05.2026 в 14:30."
    assert not set(_types(text)) & {"card", "iin", "iban", "password", "api_key", "otp"}


def test_word_numbers_fold_to_digits() -> None:
    view = fold_for_detection("номер восемь семь ноль один")
    assert "8701" in view.folded.replace(" ", "")


def test_kazakh_word_numbers() -> None:
    view = fold_for_detection("сегіз жеті нөл бір")
    assert "8701" in view.folded.replace(" ", "")


def test_homoglyph_O_in_number_context() -> None:
    card = "4000000000000002"  # Luhn-valid test number with zeros
    assert "card" in _types("карта " + card.replace("0", "O", 3))  # Latin O
    assert "card" in _types("карта " + card.replace("0", "О", 3))  # Cyrillic О
    assert "card" in _types("карта 4111 1111 1111 11l1")  # l -> 1


def test_spans_map_back_to_original() -> None:
    text = "звони 8 (701) 123-45-67 срочно"
    (span,) = [s for s in detect_spans(text) if s.type == "phone"]
    assert text[span.start : span.end] == "8 (701) 123-45-67"


def test_known_other_names_detected() -> None:
    spans = detect_spans("Айгерим сказала, что придёт", known_names=("Айгерим",))
    assert [s.type for s in spans] == ["person"]
