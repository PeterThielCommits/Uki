"""E-mail written to dodge filters: 'ivan [at] mail.ru', 'ivan(at)mail(dot)ru'."""

from __future__ import annotations

import time

import pytest

from uki.pii.detect import detect_spans
from uki.pii.scrub import ScrubContext, scrub


@pytest.mark.parametrize(
    "text",
    [
        "пиши ivan.petrov [at] mail.ru",
        "ivan(at)mail.ru",
        "ivan [at] mail [dot] ru",
        "ivan.petrov{at}gmail(dot)com",
        "ivan [собака] mail.ru",
    ],
)
def test_obfuscated_email_is_removed(text: str) -> None:
    spans = [s for s in detect_spans(text) if s.type == "email"]
    assert spans, text
    out = scrub(text, ScrubContext("other", salt=b"s" * 16)).text
    assert "ivan" not in out and "mail" not in out, out
    assert scrub(out, ScrubContext("other", salt=b"s" * 16)).text == out


@pytest.mark.parametrize("text", ["встретимся at noon", "look (at) this", "the cat [at] home", "at the mall"])
def test_plain_at_is_not_an_email(text: str) -> None:
    assert detect_spans(text) == []


def test_obfuscated_email_scan_is_linear() -> None:
    t0 = time.monotonic()
    detect_spans("a " * 50_000 + "[at] " * 20_000 + "x(dot)" * 20_000)
    assert time.monotonic() - t0 < 3.0
