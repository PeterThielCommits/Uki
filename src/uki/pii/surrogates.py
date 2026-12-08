"""Deterministic, idempotent name surrogates (no reversible mapping is stored)."""

from __future__ import annotations

import hashlib
import hmac

SURROGATES_RU = ("Вера", "Глеб", "Лидия", "Тимур", "Зоя", "Марк", "Нина", "Роман")
SURROGATES_KK = ("Ақбота", "Ерлан", "Гүлнар", "Санжар", "Әсел", "Нұржан", "Лаура", "Тимур")
SURROGATE_SET = frozenset(SURROGATES_RU + SURROGATES_KK)


def surrogate_for(name: str, salt: bytes) -> str:
    base = name[:1].upper() + name[1:]
    if base in SURROGATE_SET:
        return base  # fixed point -> scrub is idempotent
    pool = SURROGATES_KK if any(c in "әғқңөұүһі" for c in name.lower()) else SURROGATES_RU
    digest = hmac.new(salt, name.lower().encode("utf-8"), hashlib.sha256).digest()
    return pool[digest[0] % len(pool)]
