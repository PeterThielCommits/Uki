"""A secret that overlaps a longer non-secret span must stay a secret (type, count, index barrier)."""

from __future__ import annotations

import pytest

from uki.core.types import Author, Lang, Record, Source
from uki.pii.detect import SECRET_TYPES, detect_spans
from uki.pii.scrub import ScrubContext, scrub
from uki.rag.index import RagIndex

CASES = [
    ("проспект Достык карта 4111 1111 1111 1111", "4111 1111 1111 1111"),
    ("ул. Абая 5 пароль: hunter2xyz", "hunter2xyz"),
    ("мкр. Самал-2 пароль qwerty123 дом 4", "qwerty123"),
    ("улица Ленина код 4521 смс", "4521"),
]


@pytest.mark.parametrize(("text", "secret"), CASES)
def test_secret_inside_address_is_still_a_secret_span(text: str, secret: str) -> None:
    spans = detect_spans(text)
    covered = [s for s in spans if s.type in SECRET_TYPES and text[s.start : s.end].find(secret) >= 0]
    assert covered, [(s.type, text[s.start : s.end]) for s in spans]


@pytest.mark.parametrize(("text", "secret"), CASES)
def test_scrub_removes_and_counts_the_secret(text: str, secret: str) -> None:
    res = scrub(text, ScrubContext(author_role="user", salt=b"s" * 16, drop_if_secrets_at_least=1))
    assert secret not in res.text
    assert res.dropped, dict(res.counts)


def _record(text: str) -> Record:
    return Record(
        id="rec_" + "0" * 16,
        source=Source("txt", "u" * 16),
        author=Author("user"),
        ts="1970-01-01T00:00:00Z",
        lang=Lang("ru", "cyrl"),
        text=text,
    )


@pytest.mark.parametrize(("text", "secret"), CASES)
def test_index_refuses_unscrubbed_chunk_with_secret(text: str, secret: str) -> None:
    idx = RagIndex()
    try:
        rep = idx.add_record(_record(text))
        assert rep.added == 0
        assert rep.skipped_secret >= 1
        assert idx.count() == 0
    finally:
        idx.close()


def test_non_secret_merge_keeps_longest_type() -> None:
    """The fix must not change non-secret merging: address + person still resolve by length."""
    spans = detect_spans("Анна Иванова живёт: ул. Абая 5", known_names=["Анна Иванова"])
    assert {s.type for s in spans} == {"person", "address"}


@pytest.mark.parametrize(
    "text", ["[PASSWORD]", "x [PASSWORD] ok", "[ADDRESS][PASSWORD]", "ул. Абая 5 пароль: hunter2xyz"]
)
def test_scrub_is_idempotent_and_labels_are_not_secrets(text: str) -> None:
    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    once = scrub(text, ctx)
    twice = scrub(once.text, ctx)
    assert twice.text == once.text
    assert not twice.counts, dict(twice.counts)


# --- several secrets glued in one digit run: every one of them must go, not only the first ----------------------
@pytest.mark.parametrize(
    "text",
    [
        "карта 4111 1111 1111 1111 4242 4242 4242 4242",
        "4111111111111111 5555555555554444",
        "ИИН 780302418666 080814657508",
        "карты: 4111111111111111 5555555555554444 4012888888881881",
        "пароль: x1 4111111111111111 780302418666 5555555555554444",
    ],
)
def test_every_number_in_a_long_digit_run_is_removed(text: str) -> None:
    from uki.pii.detect import SECRET_TYPES

    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    once = scrub(text, ctx)
    leftovers = [s.type for s in detect_spans(once.text) if s.type in SECRET_TYPES]
    assert not leftovers, once.text
    digits_left = "".join(c for c in once.text if c.isdigit())
    assert len(digits_left) <= 1, once.text  # the only digit allowed to survive is the one in "x1"


# --- lists of phone numbers: separators glue them into one digit run that is neither a phone nor a card ---------
@pytest.mark.parametrize(
    "text",
    [
        "77708867042 77558196482",
        "87708867042\n87558196482",
        "8 770 886 70 42\n8 755 819 64 82",
        "Контакты:\n87708867042\n87558196482\n87001234567",
        "+7 770 886 70 42 +7 755 819 64 82",
    ],
)
def test_every_phone_in_a_list_is_removed(text: str) -> None:
    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    once = scrub(text, ctx)
    assert not [c for c in once.text if c.isdigit()], once.text
    assert scrub(once.text, ctx).text == once.text


def test_phone_followed_by_iin_in_one_run_is_both_removed_in_one_pass() -> None:
    """Idempotence: the phone used to survive the first pass (glued to the IIN) and die on the second."""
    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    once = scrub("+7 770 886 70 42 540910306533 код", ctx)
    assert not [c for c in once.text if c.isdigit()], once.text
    assert scrub(once.text, ctx).text == once.text


# --- IBAN: the matcher swallowed the next alphanumeric words and the checksum then failed on the whole -----------
def _iban(seed: int = 7) -> str:
    import random

    from uki.synth.numbers import make_iban_kz

    return make_iban_kz(random.Random(seed))


@pytest.mark.parametrize(
    "tail", [" thanks", " thanks a lot", " ok", " a1", " 5000 tenge", " please pay", "\nnext line 12345 abc", "."]
)
def test_iban_followed_by_latin_words_or_numbers_is_removed(tail: str) -> None:
    iban = _iban()
    spaced = " ".join(iban[i : i + 4] for i in range(0, len(iban), 4))
    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    for shown in (iban, spaced):
        out = scrub(f"my IBAN {shown}{tail}", ctx)
        assert "[IBAN]" in out.text and iban[:6] not in out.text.replace(" ", ""), out.text
        assert out.dropped is False and out.counts["iban"] == 1
        assert out.text.endswith(tail), out.text  # only the IBAN goes, the words after it stay


def test_two_ibans_with_words_between_are_both_removed() -> None:
    a, b = _iban(1), _iban(2)
    out = scrub(f"from {a} to {b} done", ScrubContext(author_role="user", salt=b"s" * 16))
    assert out.counts["iban"] == 2 and "KZ" not in out.text.replace("[IBAN]", ""), out.text


def test_random_alphanumeric_codes_are_not_ibans() -> None:
    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    for code in ("AB12CD3456EF78GH", "SKU AB12 CD34 56EF 78GH 90", "ab12 cd34 ef56 gh78 ij90 kl12"):
        assert scrub(f"артикул {code} в наличии", ctx).counts.get("iban", 0) == 0


# --- a number glued to a neighbour that is itself PII is found once the neighbour is masked -------------------------
def test_iin_glued_to_a_preceding_number_is_removed_in_one_pass() -> None:
    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    text = "KZ508869EU6NJC5CHY70 — 525052 231089 KZ508869EU6NJC5CHY70 ул. Абая 5"
    once = scrub(text, ctx)
    assert "525052" not in once.text and scrub(once.text, ctx).text == once.text, once.text


def test_scrub_labels_in_a_row_are_not_a_password() -> None:
    ctx = ScrubContext(author_role="user", salt=b"s" * 16)
    for text in ("password [PASSWORD][PHONE]", "пароль: [PASSWORD][PHONE][CARD] ok", "pin [OTP]."):
        out = scrub(text, ctx)
        assert out.text == text and not out.counts, (text, out.text, dict(out.counts))
