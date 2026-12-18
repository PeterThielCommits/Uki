"""Detection-only view of a text (never stored).

Folds: unicode format chars (Cf: zero-width, bidi marks, soft hyphen) are dropped, and so are combining marks
(Mn/Me: keycaps, strike-through, variation selectors) that follow a digit; every decimal digit becomes ASCII;
Unicode dashes (hyphen, non-breaking hyphen, figure dash, minus) become "-"; NFKC per character (full-width
letters); numbers written in words (RU/KZ/EN, composite RU/KZ numerals, see numwords.py) become digits and a comma
between number words is dropped; a whitespace run of 4-6 characters keeps only 3 (justified / PDF spacing);
letter look-alikes of 0/1 become digits *only strictly inside* a number-like run (a real digit on both sides),
so that trailing words like "о", "I", "ok" never glue to a number.

Every folded character keeps the [start, end) range of the original text it came from.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass

from uki.lang.normalize import fold_punct
from uki.pii.numwords import COMMA_GAP, number_words
from uki.pii.validators import iin_ok

_HOMO = {"O": "0", "o": "0", "О": "0", "о": "0", "l": "1", "I": "1", "|": "1", "З": "3"}
SEP = r"[\s\-./_()—–]"
_DIGITISH_RUN = re.compile(rf"[0-9](?:{SEP}{{0,3}}[0-9OoОоlI|З]){{3,40}}")
_MARKS = frozenset({"Mn", "Me"})
_WIDE_SPACE = re.compile(r"(?<!\s)\s{4,6}(?!\s)")  # wider runs are table columns: keep them apart
_KEEP_SPACES = 3
# Characters which are unchanged by _fold_char and cannot be combining or format marks.
_PLAIN = re.compile(r"[\x00-\x7fА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]*")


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
    if not any(c in text for c in _HOMO):
        return frozenset()
    out: set[int] = set()
    for m in _DIGITISH_RUN.finditer(text):
        run = m.group(0)
        before = text[m.start() - 1 : m.start()]
        after = text[m.end() : m.end() + 1]
        if (before and before.isalpha()) or (after and after.isalnum()):
            continue  # part of an alphanumeric token (IBAN, key): never rewrite
        real = [i for i, c in enumerate(run) if c.isdigit()]
        homos = [i for i, c in enumerate(run) if c in _HOMO]
        if len(real) < 4 or (len(real) / (len(real) + len(homos)) < 0.6 and not _is_iin(run)):
            continue
        lo, hi = real[0], real[-1]
        out.update(m.start() + i for i in homos if lo < i < hi)
    return frozenset(out)


def _is_iin(run: str) -> bool:
    """A zero-heavy IIN written with letter O ("9OO1O13OOOO7") is below the look-alike ratio but checksums."""
    digits = "".join(_HOMO.get(c, c) for c in run if c.isdigit() or c in _HOMO)
    return len(digits) == 12 and iin_ok(digits)


def _is_digit(ch: str) -> bool:
    if ch.isascii():  # fast path (the bulk of a chat): only 0-9 are ASCII digits, and NFKC leaves ASCII alone
        return "0" <= ch <= "9"
    return unicodedata.decimal(ch, None) is not None or unicodedata.normalize("NFKC", ch)[:1].isdigit()


def _dropped(text: str) -> frozenset[int]:
    """Marks glued to a digit (keycap "8\ufe0f\u20e3", strike-through) and the 4th+ space of a 4-6 space run."""
    out: set[int] = set()
    after_digit = False
    for i, ch in enumerate(text):
        if ch.isascii():  # no ASCII char is a mark (Mn/Me) or a format char (Cf): it only decides `after_digit`
            after_digit = "0" <= ch <= "9"
            continue
        cat = unicodedata.category(ch)
        if cat in _MARKS and after_digit:
            out.add(i)
        elif cat != "Cf":
            after_digit = _is_digit(ch)
    for m in _WIDE_SPACE.finditer(text):
        out.update(range(m.start() + _KEEP_SPACES, m.end()))
    return frozenset(out)


@functools.lru_cache(maxsize=8192)  # pure function of (char, flag); non-ASCII folds are the costly ones
def _fold_char(ch: str, is_homo: bool) -> str | None:
    if ch.isascii():  # ASCII is never Cf, never a non-ASCII digit, and fold_punct / NFKC leave it unchanged
        return _HOMO[ch] if is_homo else ch
    if unicodedata.category(ch) == "Cf":
        return None
    if is_homo:
        return _HOMO[ch]
    if unicodedata.category(ch) == "Nd":
        return str(unicodedata.decimal(ch))
    return unicodedata.normalize("NFKC", fold_punct(ch))[:1] or ch


def _commas_between_number_words(text: str, numbers: list[tuple[int, int]]) -> frozenset[int]:
    out: set[int] = set()
    for (_, a_end), (b_start, _) in zip(numbers, numbers[1:], strict=False):
        if COMMA_GAP.fullmatch(text, a_end, b_start):
            out.add(text.index(",", a_end, b_start))
    return frozenset(out)


def fold_for_detection(text: str) -> FoldedView:
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    homo = _homoglyph_positions(text)
    numbers = number_words(text)
    if not homo and not numbers and _PLAIN.fullmatch(text) and not _WIDE_SPACE.search(text):
        offsets = tuple(range(len(text) + 1))
        return FoldedView(text, text, offsets[:-1], offsets[1:])

    skip = _dropped(text) | _commas_between_number_words(text, [(n.start, n.end) for n in numbers])

    def push(i: int) -> None:
        out = None if i in skip else _fold_char(text[i], i in homo)
        if out is not None:
            chars.append(out)
            starts.append(i)
            ends.append(i + 1)
        elif ends and ends[-1] == i and unicodedata.category(text[i]) in _MARKS:
            ends[-1] = i + 1  # a keycap / strike-through mark belongs to its digit: a span ending there covers it

    pos = 0
    for num in numbers:
        for i in range(pos, num.start):
            push(i)
        chars.extend(num.digits)
        starts.extend([num.start] * len(num.digits))
        ends.extend([num.end] * len(num.digits))
        pos = num.end
    for i in range(pos, len(text)):
        push(i)
    return FoldedView(text, "".join(chars), tuple(starts), tuple(ends))
