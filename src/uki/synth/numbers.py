"""Generators of form-valid but non-existent identifiers for canaries and PII corpora."""

from __future__ import annotations

import random
import string

from uki.pii.validators import iin_control_digit, luhn_checksum

# Test-range BINs (documented test card prefixes) to avoid colliding with real issued cards.
_TEST_BINS = ("400000", "411111", "510000", "222300", "440043")


def make_card(rng: random.Random) -> str:
    body = rng.choice(_TEST_BINS) + "".join(rng.choice(string.digits) for _ in range(9))
    check = (10 - luhn_checksum(body + "0")) % 10
    return body + str(check)


def make_iin(rng: random.Random) -> str:
    while True:
        year = rng.randint(1950, 2008)
        month, day = rng.randint(1, 12), rng.randint(1, 28)
        century_digit = (3 if year < 2000 else 5) + rng.randint(0, 1)
        first11 = f"{year % 100:02d}{month:02d}{day:02d}{century_digit}" + "".join(
            rng.choice(string.digits) for _ in range(4)
        )
        control = iin_control_digit(first11)
        if control is not None:
            return first11 + str(control)


def make_iban_kz(rng: random.Random) -> str:
    bban = "".join(rng.choice(string.digits) for _ in range(3)) + "".join(
        rng.choice(string.digits + string.ascii_uppercase) for _ in range(13)
    )
    rearranged = bban + "KZ00"
    check = 98 - int("".join(str(int(c, 36)) for c in rearranged)) % 97
    return f"KZ{check:02d}{bban}"


def make_phone_kz(rng: random.Random) -> str:
    return (
        "+7 7"
        + f"{rng.randint(0, 9)}{rng.randint(0, 9)} {rng.randint(100, 999)} {rng.randint(10, 99)} "
        + str(rng.randint(10, 99))
    )


def make_password(rng: random.Random) -> str:
    alphabet = string.ascii_letters + string.digits + "!#$%"
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(10, 14)))


def make_api_key(rng: random.Random) -> str:
    return "sk-" + "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(32))


def make_otp(rng: random.Random) -> str:
    return "".join(rng.choice(string.digits) for _ in range(6))
