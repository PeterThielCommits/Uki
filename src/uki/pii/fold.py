"""Detection-only view of a text (never stored).

Folds: unicode format chars (Cf: zero-width, bidi marks, soft hyphen) are dropped, every decimal digit
becomes ASCII, NFKC per character (full-width letters), word-numbers (RU/KZ/EN) become digits, and
letter look-alikes of 0/1 become digits *only strictly inside* a number-like run (a real digit on both
sides), so that trailing words like "о", "I", "ok" never glue to a number.

Every folded character keeps the [start, end) range of the original text it came from.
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
SEP = r"[\s\-./_()—–]"
_DIGITISH_RUN = re.compile(rf"[0-9](?:{SEP}{{0,3}}[0-9OoОоlI|З]){{3,40}}")


@dataclass(frozen=True)
class FoldedView:
    original: str
    folded: str
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def to_original(self, a: int, b: int) -> tuple[int, int]:
        return self.starts[a], self.ends[b - 1]


def _homoglyph_positions(text: str) -> frozenset[int]:
    """Look-alike positions strictly between the first and last real digit of a number-like run."""
    out: set[int] = set()
    for m in _DIGITISH_RUN.finditer(text):
        run = m.group(0)
        before = text[m.start() - 1 : m.start()]
        after = text[m.end() : m.end() + 1]
        if (before and before.isalpha()) or (after and after.isalnum()):
            continue  # part of an alphanumeric token (IBAN, key): never rewrite
        real = [i for i, c in enumerate(run) if c.isdigit()]
        homos = [i for i, c in enumerate(run) if c in _HOMO]
        if len(real) < 4 or len(real) / (len(real) + len(homos)) < 0.6:
            continue
        lo, hi = real[0], real[-1]
        out.update(m.start() + i for i in homos if lo < i < hi)
    return frozenset(out)


def _fold_char(ch: str, is_homo: bool) -> str | None:
    if unicodedata.category(ch) == "Cf":
        return None
    if is_homo:
        return _HOMO[ch]
    if unicodedata.category(ch) == "Nd":
        return str(unicodedata.decimal(ch))
    return unicodedata.normalize("NFKC", ch)[:1] or ch


def fold_for_detection(text: str) -> FoldedView:
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    homo = _homoglyph_positions(text)

    def push(i: int) -> None:
        out = _fold_char(text[i], i in homo)
        if out is not None:
            chars.append(out)
            starts.append(i)
            ends.append(i + 1)

    pos = 0
    for m in _WORD_RE.finditer(text):
        for i in range(pos, m.start()):
            push(i)
        chars.append(_WORD_DIGITS[m.group(1).lower()])
        starts.append(m.start())
        ends.append(m.end())
        pos = m.end()
    for i in range(pos, len(text)):
        push(i)
    return FoldedView(text, "".join(chars), tuple(starts), tuple(ends))
