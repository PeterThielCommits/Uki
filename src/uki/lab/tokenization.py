"""M1 tokenization metrics: fertility (tokens/word) and bytes/token per language variant."""

from __future__ import annotations

import re
from typing import Any

from uki.lang.translit import cyrl_to_latn

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_INFORMAL = str.maketrans({"ä": "a", "ğ": "g", "ñ": "n", "ö": "o", "ū": "u", "ü": "u", "ı": "i", "Ä": "A", "Ğ": "G",
                           "Ñ": "N", "Ö": "O", "Ū": "U", "Ü": "U"})  # fmt: skip


_RU_KEYBOARD = str.maketrans("әғқңөұүһіӘҒҚҢӨҰҮҺІ", "агкноуухыАГКНОУУХЫ")


def ru_keyboard_kk(kk_cyrl: str) -> str:
    """Kazakh typed on a Russian keyboard the way a real class chat does it (ADR-0033): Kazakh letters go to the
    nearest Russian key, and і goes to ы — 90 % of і-words in that chat (73 of 81 tokens) use ы, not и. `kk_fold`
    (і → и) is the other, rarer habit."""
    return kk_cyrl.translate(_RU_KEYBOARD)


def informal_translit(kk_cyrl: str) -> str:
    """Approximate informal 'Kazakh in Latin keyboard' text: 2021 Latin with diacritics stripped."""
    return cyrl_to_latn(kk_cyrl).replace("ş", "sh").replace("Ş", "Sh").translate(_INFORMAL)


_RU_INFORMAL = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "zh", "з": "z", "и": "i", "й": "y",
    "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f",
    "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}  # fmt: skip


def ru_informal_translit(ru_cyrl: str) -> str:
    """Approximate informal 'Russian in Latin keyboard' text (zh/kh/ch/sh/ya: the common chat romanisation).

    A control for Kazakh-translit detection: without it, a detector that calls every Latin text Kazakh would look
    perfect on the kk-translit variant."""
    out = []
    for ch in ru_cyrl:
        lat = _RU_INFORMAL.get(ch.lower(), ch)
        out.append(lat[:1].upper() + lat[1:] if ch.isupper() and lat else lat)
    return "".join(out)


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
