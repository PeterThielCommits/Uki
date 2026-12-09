"""Review 3: e-mails with Cyrillic parts, look-alike letters or spaces around '@'."""

from __future__ import annotations

import pytest

from uki.pii.scrub import ScrubContext, scrub

CTX = ScrubContext(author_role="other", salt=b"s" * 16)


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("пиши на ivan@почта.рф", "почта.рф"),
        ("пиши на иван@mail.ru", "иван"),
        ("пиши на ivan.petrov@mаil.ru", "ivan.petrov"),
        ("пиши на ivan @ mail.ru", "ivan"),
        ("пиши на ivan собака mail.ru", "ivan"),
        ("жаз: aigerim@пошта.қаз", "aigerim"),
    ],
)
def test_email_variants(text: str, secret: str) -> None:
    out = scrub(text, CTX)
    assert secret not in out.text, out.text
    assert out.counts.get("email") == 1
