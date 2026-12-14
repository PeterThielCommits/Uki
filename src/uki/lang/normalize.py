"""Normalization.

`normalize_text` is for storage: NFC, whitespace, zero-width chars, newlines. It deliberately keeps
the user's typography («ёлочки», em-dashes): that *is* their style, which the personal LoRA learns.
`fold_punct` is for detection/matching only (never stored).
"""

from __future__ import annotations

import re
import unicodedata

_QUOTES = str.maketrans({"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "‚": "'"})
_DASHES = re.compile(r"[\u2010-\u2015\u2212]")
_SPACES = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
_ZERO_WIDTH = re.compile(r"[\u200b-\u200d\u2060\ufeff]")
_EMOJI_SIDE = frozenset({"So", "Sk", "Mn"})  # pictograph, skin-tone modifier, variation selector U+FE0F


def _zero_width(m: re.Match[str]) -> str:
    """Drop a zero-width char, except a ZWJ that joins an emoji sequence (👨‍👩‍👧 must not split into three)."""
    s, i = m.string, m.start()
    joins = m.group() == "\u200d" and 0 < i < len(s) - 1
    if joins and unicodedata.category(s[i - 1]) in _EMOJI_SIDE and unicodedata.category(s[i + 1]) == "So":
        return m.group()
    return ""


def drop_zero_width(text: str) -> str:
    """Remove zero-width characters (an emoji-joining ZWJ stays); nothing else is touched."""
    return _ZERO_WIDTH.sub(_zero_width, text)


def normalize_text(text: str) -> str:
    out = unicodedata.normalize("NFC", text)
    out = _ZERO_WIDTH.sub(_zero_width, out).replace("\r\n", "\n").replace("\r", "\n")
    out = "\n".join(_SPACES.sub(" ", line).strip() for line in out.split("\n"))
    return out.strip()


def fold_punct(text: str) -> str:
    return _DASHES.sub("-", text.translate(_QUOTES))
