"""Kazakh suffix stripper for lexical search (ADR-0031): agglutinative chains peeled from the end.

Kazakh glues suffixes in a fixed order: root + plural + possessive + case (+ the attributive -дағы / -ғы, or a
personal ending). "кітаптарымыздан" = кітап + тар + ымыз + дан. Cutting a fixed three letters (the M7 rule) keeps
"кітаптарымыз" and misses every other form of "кітап"; peeling the chain finds the root, and the FTS5 prefix query
"кітап"* then matches all of its forms in the index.

Works on `kk_fold`-ed text (ә→а, і→и, ң→н, ғ→г, қ→к, ө→о, ұ/ү→у, һ→х) because the index and the query are folded
before stemming; the suffix table below is written in Kazakh and folded at import. Rules:
- longest suffix first, up to `_MAX_STEPS` suffixes per word;
- the remaining stem keeps at least `min_len` letters and a vowel, so short roots ("ел", "су") are left alone;
- one-letter suffixes (dative -а/-е, possessive -ы/-і, accusative -н) only when the stem stays >= `min_len + 2`,
  they are too common at the end of roots ("Алматы", "бала").
Heuristic, not a morphological analyser: no vowel harmony check, no verb paradigms beyond common tense and
participle endings. A native-speaker review of the table is open (Q8).
"""

from __future__ import annotations

_RAW_SUFFIXES = (
    # attributive locative and relative adjectives: үйдегі, қаладағы, бүгінгі
    "дағы дегі тағы тегі ндағы ндегі ғы гі қы кі "
    # plural
    "лар лер дар дер тар тер "
    # possessive (1st/2nd/3rd person, polite)
    "ымыз іміз мыз міз ыңыз іңіз ңыз ңіз ың ің ым ім сы сі "
    # genitive, accusative, dative, locative, ablative, instrumental
    "ның нің дың дің тың тің ны ні ды ді ты ті "
    "ға ге қа ке на не "
    "нда нде да де та те "
    "нан нен дан ден тан тен "
    "менен бенен пенен мен бен пен "
    # predicative personal endings
    "мын мін бын бін пын пін сың сің сыз сіз "
    # common verb forms: present/future, past, participles, verbal adjectives, infinitive
    "атын етін йтын йтін ады еді йды йді ған ген қан кен "
    # one-letter endings, guarded below: dative -а/-е, possessive -ы/-і, accusative -н
    "а е ы і н"
)
_VOWELS = frozenset("аеиоуыэюяё")
_MAX_STEPS = 4

_FOLD = str.maketrans("әғқңөұүһіё", "агкноуухие")


def _fold(s: str) -> str:
    return s.lower().translate(_FOLD)


_SUFFIXES = tuple(sorted({_fold(s) for s in _RAW_SUFFIXES.split()}, key=lambda s: (-len(s), s)))


def kk_stem(word: str, min_len: int = 3) -> str:
    """Root guess for one folded, lower-case Kazakh word; returns the word unchanged when nothing safe can go."""
    stem = word
    for _ in range(_MAX_STEPS):
        for suf in _SUFFIXES:
            if not stem.endswith(suf):
                continue
            rest = stem[: -len(suf)]
            need = min_len + 2 if len(suf) == 1 else min_len
            if len(rest) >= need and any(c in _VOWELS for c in rest):
                stem = rest
                break
        else:
            return stem
    return stem
