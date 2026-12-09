"""Checksum validators (Appendix D.1): Luhn, Kazakhstan IIN/BIN, IBAN (mod-97)."""

from __future__ import annotations

import datetime

_W1 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_W2 = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)
_CENTURY = {1: 1800, 2: 1800, 3: 1900, 4: 1900, 5: 2000, 6: 2000}


def luhn_checksum(digits: str) -> int:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10


def luhn_ok(digits: str) -> bool:
    if not (digits.isascii() and digits.isdigit()) or not 13 <= len(digits) <= 19:
        return False
    return luhn_checksum(digits) == 0


def iin_control_digit(first11: str) -> int | None:
    d = [int(c) for c in first11]
    c = sum(w * x for w, x in zip(_W1, d, strict=True)) % 11
    if c == 10:
        c = sum(w * x for w, x in zip(_W2, d, strict=True)) % 11
        if c == 10:
            return None
    return c


def iin_checksum_ok(s: str) -> bool:
    """Any 12-digit number with a correct control digit (IIN or BIN) — a masking candidate."""
    if len(s) != 12 or not (s.isascii() and s.isdigit()):
        return False
    return iin_control_digit(s[:11]) == int(s[11])


def iin_ok(s: str) -> bool:
    """Personal IIN: checksum + century/gender digit + real birth date."""
    if not iin_checksum_ok(s):
        return False
    century = _CENTURY.get(int(s[6]))
    if century is None:
        return False
    try:
        datetime.date(century + int(s[0:2]), int(s[2:4]), int(s[4:6]))
    except ValueError:
        return False
    return True


def iban_ok(s: str) -> bool:
    s = "".join(c for c in s if not c.isspace() and c != "-").upper()
    if not (15 <= len(s) <= 34) or not (s.isascii() and s.isalnum()):
        return False
    if s.startswith("KZ") and len(s) != 20:
        return False
    rearranged = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1
