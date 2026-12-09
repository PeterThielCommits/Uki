"""OTP / PIN / CVV phrasings seen in bank and service messages must not leak (context before AND after the number)."""

from __future__ import annotations

import pytest

from uki.pii.detect import detect_spans
from uki.pii.scrub import ScrubContext, scrub

LEAKS = [
    ("код 482913 482913", "482913 482913"),
    ("Ваш код подтверждения для входа в сервис Kaspi: 482913", "482913"),
    ("482913 is your verification code", "482913"),
    ("482913 — ваш код подтверждения", "482913"),
    ("Kaspi.kz: 4829 - никому не сообщайте", "4829"),
    ("Use 482913 to verify your account", "482913"),
    ("ПИН: 4829", "4829"),
    ("пин 4829", "4829"),
    ("cvv2 482", "482"),
    ("CVC2: 482", "482"),
    ("token 482913", "482913"),
    ("токен 482913", "482913"),
    ("1234 - код из банка", "1234"),
    ("Одноразовый код 482913", "482913"),
]


@pytest.mark.parametrize(("text", "secret"), LEAKS)
def test_secret_is_detected(text: str, secret: str) -> None:
    spans = detect_spans(text)
    assert any(secret in text[s.start : s.end] or text[s.start : s.end] in secret for s in spans), (text, spans)
    out = scrub(text, ScrubContext("other", salt=b"s" * 16)).text
    assert secret.split()[0] not in out, out


@pytest.mark.parametrize(
    "text",
    [
        "в 2024 году мы выпустили релиз",
        "заказ 12345 доставлен вчера",
        "цена 5000 тенге за штуку",
        "в 2023 году было 1500 пользователей",
        "встреча в 1830 у входа",
    ],
)
def test_plain_numbers_are_left_alone(text: str) -> None:
    assert detect_spans(text) == []
