"""Review 3: the password value after a multi-word qualifier / colon / wide spacing must not leak."""

from __future__ import annotations

import pytest

from uki.pii.detect import detect_spans
from uki.pii.scrub import ScrubContext, scrub

CTX = ScrubContext(author_role="other", salt=b"s" * 16)
SECRET = "Zx9vbn7Q"

LEAKS = [
    f"пароль от wi-fi: {SECRET}",
    f"пароль от Kaspi Gold: {SECRET}",
    f"пароль от моего аккаунта: {SECRET}",
    f"пароль на вход: {SECRET}",
    f"пароль от eGov.kz: {SECRET}",
    f"пароль от Wi‑Fi: {SECRET}",
    f"пароль:    {SECRET}",
    f"құпия сөзі мынау: {SECRET}",
    f"паролем {SECRET} зайди",
]


@pytest.mark.parametrize("text", LEAKS)
def test_password_value_is_removed(text: str) -> None:
    out = scrub(text, CTX).text
    assert SECRET not in out, out
    assert "[PASSWORD]" in out


@pytest.mark.parametrize("text", ["CVV код 482", "cvv code: 482", "PIN код 4821"])
def test_cvv_or_pin_value_after_code_word(text: str) -> None:
    value = text.split()[-1]
    assert value not in scrub(text, CTX).text


def test_bracketed_caps_password_is_not_mistaken_for_a_label() -> None:
    out = scrub("пароль: [ADMIN]", CTX).text
    assert "ADMIN" not in out, out


def test_real_labels_still_skipped() -> None:
    once = scrub("пароль: Qwerty!2024 и всё", CTX).text
    assert scrub(once, CTX).text == once
    assert not [s for s in detect_spans("пароль: [PASSWORD]") if s.type == "password"]
