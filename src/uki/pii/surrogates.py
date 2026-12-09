"""Deterministic, idempotent name surrogates (no reversible mapping is stored)."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable

SURROGATES_RU = ("Вера", "Глеб", "Лидия", "Тимур", "Зоя", "Марк", "Нина", "Роман")
SURROGATES_KK = ("Ақбота", "Ерлан", "Гүлнар", "Санжар", "Әсел", "Нұржан", "Лаура", "Тимур")
SURROGATE_SET = frozenset(SURROGATES_RU + SURROGATES_KK)


_FOLD = str.maketrans("әғқңөұүһіё", "агкноуухие")


def _cap(name: str) -> str:
    return name[:1].upper() + name[1:]


def _key(name: str) -> str:
    """One key per name however it is typed: contacts are often saved without Kazakh letters ("Нуржан")."""
    return name.strip().casefold().translate(_FOLD)


def surrogate_for(name: str, salt: bytes, exclude: Iterable[str] = ()) -> str:
    """Surrogates are fixed points (scrub is idempotent) unless a real contact has that name: names in `exclude`
    (the known contacts) are never a surrogate and never map to themselves, or the real name would survive."""
    taken = {_key(n) for n in exclude}
    base = _cap(name)
    if base in SURROGATE_SET and _key(base) not in taken:
        return base  # fixed point -> scrub is idempotent
    kk = any(c in "әғқңөұүһі" for c in name.lower())
    pool = [n for n in (SURROGATES_KK if kk else SURROGATES_RU) if _key(n) not in taken]
    pool = pool or sorted(n for n in SURROGATE_SET if _key(n) not in taken)
    if not pool:
        return "[PERSON]"  # every surrogate is a real contact: fall back to the label
    digest = hmac.new(salt, name.lower().encode("utf-8"), hashlib.sha256).digest()
    return pool[digest[0] % len(pool)]
