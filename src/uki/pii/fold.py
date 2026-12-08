"""Detection-only view of a text (never stored): word-numbers -> digits, digit homoglyphs -> digits.

Every folded character keeps the [start, end) range of the original text it came from, so spans
found in the folded view map back to the original exactly.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WORD_DIGITS = {
    "ноль": "0", "нуль": "0", "один": "1", "одна": "1", "два": "2", "две": "2", "три": "3", "четыре": "4",
    "пять": "5", "шесть": "6", "семь": "7", "восемь": "8", "девять": "9",
    "нөл": "0", "бір": "1", "екі": "2", "үш": "3", "төрт": "4", "бес": "5", "алты": "6", "жеті": "7",
    "сегіз": "8", "тоғыз": "9",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9",
}  # fmt: skip
_WORD_RE = re.compile(r"(?<!\w)(" + "|".join(sorted(_WORD_DIGITS, key=len, reverse=True)) + r")(?!\w)", re.IGNORECASE)
_HOMO = {"O": "0", "o": "0", "О": "0", "о": "0", "l": "1", "I": "1", "|": "1", "З": "3"}


@dataclass(frozen=True)
class FoldedView:
    original: str
    folded: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def to_original(self, a: int, b: int) -> tuple[int, int]:
        return self.starts[a], self.ends[b - 1]


_DIGITISH_RUN = re.compile(r"[0-9OoОоlI|З](?:[ \-.()]{0,3}[0-9OoОоlI|З]){3,40}")


def _homoglyph_positions(text: str) -> frozenset[int]:
    """Homoglyph positions inside number-like runs (>= 4 real digits and >= 60% real digits)."""
    out: set[int] = set()
    for m in _DIGITISH_RUN.finditer(text):
        run = m.group(0)
        digits = sum(c.isdigit() for c in run)
        homos = sum(c in _HOMO for c in run)
        if digits >= 4 and digits / (digits + homos) >= 0.6:
            out.update(m.start() + i for i, c in enumerate(run) if c in _HOMO)
    return frozenset(out)


def fold_for_detection(text: str) -> FoldedView:
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    pos = 0
    homo = _homoglyph_positions(text)
    for m in _WORD_RE.finditer(text):
        for i in range(pos, m.start()):
            _push_char(text, i, homo, chars, starts, ends)
        chars.append(_WORD_DIGITS[m.group(1).lower()])
        starts.append(m.start())
        ends.append(m.end())
        pos = m.end()
    for i in range(pos, len(text)):
        _push_char(text, i, homo, chars, starts, ends)
    return FoldedView(text, "".join(chars), tuple(starts), tuple(ends))


def _push_char(text: str, i: int, homo: frozenset[int], chars: list[str], starts: list[int], ends: list[int]) -> None:
    ch = text[i]
    ch = _HOMO[ch] if i in homo else unicodedata.normalize("NFKC", ch)[:1] or ch
    chars.append(ch)
    starts.append(i)
    ends.append(i + 1)
