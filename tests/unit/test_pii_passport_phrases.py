"""`passport` is a SECRET type but had no detector; secret-phrase keys beyond 'пароль'."""

from __future__ import annotations

import pytest

from uki.pii.detect import SECRET_TYPES, detect_spans
from uki.pii.scrub import ScrubContext, scrub

PASSPORTS = [
    ("Паспорт N12345678", "N12345678"),
    ("паспорт KZ 123456789", "123456789"),
    ("мой паспорт: 4510 123456", "4510 123456"),
    ("passport number AB1234567", "AB1234567"),
    ("удостоверение личности № 045678912", "045678912"),
    ("жеке куәлік 045678912", "045678912"),
    ("серия и номер паспорта 45 10 123456", "45 10 123456"),
]
PHRASES = [
    ("моя парольная фраза: корова", "корова"),
    ("секретное слово: арбуз", "арбуз"),
    ("seed phrase: apple banana cherry", "apple"),
    ("recovery phrase is lemon", "lemon"),
]


@pytest.mark.parametrize(("text", "secret"), PASSPORTS)
def test_passport_number_is_found(text: str, secret: str) -> None:
    spans = [s for s in detect_spans(text) if s.type == "passport"]
    assert spans, text
    assert any(secret in text[s.start : s.end] for s in spans), (text, spans)
    assert "passport" in SECRET_TYPES
    assert secret.split()[-1] not in scrub(text, ScrubContext("other", salt=b"s" * 16)).text


@pytest.mark.parametrize(("text", "secret"), PHRASES)
def test_secret_phrase_is_found(text: str, secret: str) -> None:
    out = scrub(text, ScrubContext("other", salt=b"s" * 16)).text
    assert secret not in out, out


@pytest.mark.parametrize(
    "text",
    [
        "паспорт готов, заберу в среду",
        "я потерял паспорт 3 дня назад",
        "passport control took 20 minutes",
        "паспорт гражданина РК",
        "для оформления нужен паспорт и ИИН",
    ],
)
def test_passport_word_alone_is_not_pii(text: str) -> None:
    assert detect_spans(text) == []
