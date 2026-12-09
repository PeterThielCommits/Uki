"""Review 3: passport / ID card forms, IBAN variants, Kazakh address order."""

from __future__ import annotations

import pytest

from uki.pii.scrub import ScrubContext, scrub

CTX = ScrubContext(author_role="other", salt=b"s" * 16)

PASSPORTS = [
    ("паспорт серии 45 10 № 123456", "123456"),
    ("паспорт: серия 4510, номер 123456", "123456"),
    ("жеке куәлігі 045678912", "045678912"),
    ("жеке куәлігімнің нөмірі 045678912", "045678912"),
    ("паспорт гражданина РК N12345678", "12345678"),
    ("паспортные данные: 4510 123456", "123456"),
    ("удостоверение № 045678912", "045678912"),
    ("уд. личности 045678912", "045678912"),
]


@pytest.mark.parametrize(("text", "secret"), PASSPORTS)
def test_passport_forms(text: str, secret: str) -> None:
    out = scrub(text, CTX)
    assert secret not in out.text, out.text
    assert out.counts.get("passport") == 1


def test_passport_series_is_removed_with_number() -> None:
    out = scrub("паспорт серии 45 10 № 123456", CTX).text
    assert "45 10" not in out, out


IBAN = "KZ86125KZT5004100100"


@pytest.mark.parametrize(
    "text",
    [
        "IBAN КZ86125KZT5004100100",
        "IBAN KZ86  125K  ZT50  0410  0100",
        "IBAN KZ86\t125K\tZT50\t0410\t0100",
        "IBAN KZ 86125KZT5004100100",
        "IBAN KZ86125КZT5004100100",
    ],
)
def test_iban_variants(text: str) -> None:
    out = scrub(text, CTX)
    assert out.counts.get("iban") == 1, out.text
    assert "5004100100" not in out.text


@pytest.mark.parametrize(
    ("text", "leaks"),
    [
        ("Абай көшесі, 15 үй, 7 пәтер", ("15", "7")),
        ("живу ул Абая 15 кв 7", ("Абая", "15", "7")),
        ("ул. Абая, д. 15, кв 7", ("15", "7")),
    ],
)
def test_address_forms(text: str, leaks: tuple[str, ...]) -> None:
    out = scrub(text, CTX).text
    for piece in leaks:
        assert piece not in out, out
