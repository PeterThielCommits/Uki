"""Numbers written as words (RU / KK / EN) for the detection fold.

Single digits ("восемь", "сегіз", "eight") and the composite numerals a phone is dictated with in RU / KK
("семьсот один", "жеті жүз бір", "пятьдесят шесть", "жетпіс сегіз"). A run of number words is split into
numbers the way it is read aloud: [hundreds] [tens | teen] [unit]; a unit followed by a unit starts a new number,
so "один два три" stays three digits. Each number keeps the original [start, end) of all its words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_UNITS = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
    "семь": 7, "восемь": 8, "девять": 9,
    "нөл": 0, "бір": 1, "екі": 2, "үш": 3, "төрт": 4, "бес": 5, "алты": 6, "жеті": 7, "сегіз": 8, "тоғыз": 9,
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}  # fmt: skip
_TEENS = {
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
}  # fmt: skip
_TENS = {
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90,
    "жиырма": 20, "отыз": 30, "қырық": 40, "елу": 50, "алпыс": 60, "жетпіс": 70, "сексен": 80, "тоқсан": 90,
}  # fmt: skip  # KK "он" (10) is left out: it is the RU pronoun "он"
_HUNDREDS = {
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900,
}  # fmt: skip
_KK_HUNDRED = "жүз"  # KK hundreds are "<unit> жүз" ("жеті жүз" = 700) or a bare "жүз" (100)
_ALL = {**_UNITS, **_TEENS, **_TENS, **_HUNDREDS, _KK_HUNDRED: 100}
_WORD = re.compile(r"(?<!\w)(" + "|".join(sorted(_ALL, key=len, reverse=True)) + r")(?!\w)", re.IGNORECASE)
_GAP = re.compile(r"\s{1,3}")  # words of one number are read with plain spaces between them
COMMA_GAP = re.compile(r"\s{0,3},\s{0,3}")  # "восемь, семь, ноль": a comma between number words is a separator


@dataclass(frozen=True)
class NumberWords:
    start: int
    end: int
    digits: str


def _parse(words: list[tuple[str, int, int]], i: int) -> tuple[NumberWords, int]:
    """One number starting at words[i] -> (number, index after it)."""
    first, n = i, len(words)

    def at(j: int) -> str:
        return words[j][0] if j < n else ""

    hundreds = tens = 0
    unit: int | None = None
    if at(i) in _HUNDREDS:
        hundreds, i = _HUNDREDS[at(i)], i + 1
    elif at(i) in _UNITS and at(i + 1) == _KK_HUNDRED:
        hundreds, i = 100 * _UNITS[at(i)], i + 2
    elif at(i) == _KK_HUNDRED:
        hundreds, i = 100, i + 1
    teen = at(i) in _TEENS
    if at(i) in _TENS or teen:
        tens, i = _TENS.get(at(i)) or _TEENS[at(i)], i + 1
    if not teen and at(i) in _UNITS and at(i + 1) != _KK_HUNDRED:
        unit, i = _UNITS[at(i)], i + 1
    value = hundreds + tens + (unit or 0)
    width = 3 if hundreds else 2 if tens else 1
    return NumberWords(words[first][1], words[i - 1][2], str(value).zfill(width)), i


def _runs(text: str) -> list[list[tuple[str, int, int]]]:
    """Number words grouped into runs separated by plain spaces only."""
    runs: list[list[tuple[str, int, int]]] = []
    for m in _WORD.finditer(text):
        word = (m.group(1).lower(), m.start(), m.end())
        if runs and _GAP.fullmatch(text, runs[-1][-1][2], m.start()):
            runs[-1] = [*runs[-1], word]
        else:
            runs.append([word])
    return runs


def number_words(text: str) -> list[NumberWords]:
    """Every number written in words, in text order."""
    out: list[NumberWords] = []
    for run in _runs(text):
        i = 0
        while i < len(run):
            num, i = _parse(run, i)
            out.append(num)
    return out
