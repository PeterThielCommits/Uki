"""M1 tokenization metrics: fertility (tokens/word) and bytes/token per language variant."""

from __future__ import annotations

import re
from typing import Any

from uki.lang.translit import cyrl_to_latn

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_INFORMAL = str.maketrans({"ä": "a", "ğ": "g", "ñ": "n", "ö": "o", "ū": "u", "ü": "u", "ı": "i", "Ä": "A", "Ğ": "G",
                           "Ñ": "N", "Ö": "O", "Ū": "U", "Ü": "U"})  # fmt: skip


def informal_translit(kk_cyrl: str) -> str:
    """Approximate informal 'Kazakh in Latin keyboard' text: 2021 Latin with diacritics stripped."""
    return cyrl_to_latn(kk_cyrl).replace("ş", "sh").replace("Ş", "Sh").translate(_INFORMAL)


def variants(ru: list[str], kk: list[str]) -> dict[str, list[str]]:
    mixed = [f"{a} {b}" for a, b in zip(kk, ru, strict=False)]
    return {
        "ru": ru,
        "kk-Cyrl": kk,
        "kk-Latn2021": [cyrl_to_latn(t) for t in kk],
        "kk-translit": [informal_translit(t) for t in kk],
        "mixed": mixed,
    }


def fertility(tokenize: Any, texts: list[str]) -> dict[str, float]:
    tokens = sum(len(tokenize(t)) for t in texts)
    words = sum(len(_WORD.findall(t)) for t in texts)
    nbytes = sum(len(t.encode("utf-8")) for t in texts)
    return {
        "tokens": tokens,
        "words": words,
        "tokens_per_word": round(tokens / max(words, 1), 4),
        "bytes_per_token": round(nbytes / max(tokens, 1), 4),
    }
