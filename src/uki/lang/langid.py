"""Segment-level language/script id for ru / kk (Cyrillic, Latin-2021, informal translit) / other.

Deterministic, dependency-free heuristic baseline (no license risk, works offline on any tier).
Accuracy is measured in REPORTS/M2; a learned LID is a W2+ candidate [VERIFY licenses].
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from uki.core.types import Primary, Script
from uki.lang.kk_keyboard import keyboard_hits
from uki.lang.latin_cues import latin_scores
from uki.lang.translit import KK_SPECIAL

_KK_LATN_DIACRITICS = frozenset("äğñöūüşıÄĞÑÖŪÜŞ")
# Sentence end, then optional closing quotes/brackets ('.""" Next', '.» Next'), then whitespace.
_SENT_END = re.compile(r"([.!?…]+[\"'»”’)\]]*)\s+")
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)

_KK_CYR_WORDS = frozenset(
    [
        "бе",
        "ба",
        "ма",
        "ме",
        "па",
        "пе",
        "мен",
        "сен",
        "ол",
        "бар",
        "жоқ",
        "иә",
        "деп",
        "емес",
        "керек",
        "жатыр",
        "болады",
        "және",
        "мына",
        "сол",
        "да",
        "де",
    ]
)
_RU_CYR_WORDS = frozenset(
    [
        "и",
        "в",
        "не",
        "на",
        "что",
        "это",
        "я",
        "ты",
        "мы",
        "вы",
        "он",
        "она",
        "как",
        "так",
        "но",
        "а",
        "с",
        "по",
        "из",
        "за",
        "для",
        "у",
        "же",
    ]
)


@dataclass(frozen=True)
class LangResult:
    primary: Primary
    script: Script
    mixed_ratio: float | None = None
    letters: int = 0
    confident: bool = False  # strong evidence (several language-specific letters / words), not a lean


_KK_ONLY = KK_SPECIAL - frozenset("іІ")  # і is also Ukrainian / Belarusian: not Kazakh evidence on its own
_KK_LETTERS_SURE = 2  # one ә/ұ/қ is a Kazakh name in a Russian sentence ("с Нұржаном"), two are Kazakh text


def _letters(text: str) -> tuple[int, int, int]:
    cyr = sum(1 for c in text if "Ѐ" <= c <= "ӿ")
    lat = sum(1 for c in text if c.isalpha() and (c.isascii() or c in _KK_LATN_DIACRITICS))
    kk = sum(1 for c in text if c in _KK_ONLY)
    return cyr, lat, kk


def _detect_cyrillic(words: list[str], kk_letters: int, cyr: int) -> tuple[Primary, bool]:
    kk_words = sum(w in _KK_CYR_WORDS for w in words)
    kk_words += keyboard_hits([w for w in words if w not in _KK_CYR_WORDS])  # Kazakh on a Russian keyboard (ADR-0033)
    ru_hits = sum(w in _RU_CYR_WORDS for w in words)
    if kk_letters >= _KK_LETTERS_SURE and kk_letters / max(cyr, 1) >= 0.01:
        return "kk", True
    kk_hits = kk_words + kk_letters  # a single Kazakh letter still leans kk
    if kk_hits > ru_hits:
        return "kk", kk_words >= _KK_LETTERS_SURE
    return "ru", ru_hits >= _KK_LETTERS_SURE and kk_letters == 0


def _detect_latin(text: str, words: list[str]) -> tuple[Primary, Script, bool]:
    if any(c in _KK_LATN_DIACRITICS for c in text):
        return "kk", "latn", True
    scores = latin_scores(words)
    best = max(("other", "ru", "kk"), key=lambda k: scores[k])  # a tie is not evidence for kk
    if scores[best] == 0 or best == "other":
        return "other", "latn", False
    runner_up = max(v for k, v in scores.items() if k != best)
    confident = scores[best] >= 2 and scores[best] >= 2 * runner_up
    return ("kk" if best == "kk" else "ru"), "translit", confident


def detect_one(text: str) -> LangResult:
    cyr, lat, kk = _letters(text)
    words = [w.lower() for w in _WORD.findall(text)]
    if cyr + lat == 0:
        return LangResult("other", "latn", None, 0)
    if cyr >= lat:
        primary, confident = _detect_cyrillic(words, kk, cyr)
        return LangResult(primary, "cyrl", None, cyr + lat, confident)
    primary, script, confident = _detect_latin(text, words)
    return LangResult(primary, script, None, cyr + lat, confident)


def split_sentences(text: str) -> list[str]:
    marked = _SENT_END.sub(lambda m: m.group(1) + "\n", text)
    return [p for p in marked.split("\n") if p.strip()]


def detect_segments(text: str) -> list[LangResult]:
    return [detect_one(p) for p in split_sentences(text)]


_MIN_SENTENCE_LETTERS = 20  # a code-switched sentence, not a name or a one-word interjection


def _switches_language(segs: list[LangResult], top: str) -> bool:
    """Code-switching: a whole sentence in the other of ru / kk, with strong evidence, makes the text mixed even
    when that sentence is short next to the rest (a Kazakh name in a Russian sentence is not such evidence)."""
    return top in ("ru", "kk") and any(
        s.primary in ("ru", "kk") and s.primary != top and s.confident and s.letters >= _MIN_SENTENCE_LETTERS
        for s in segs
    )


def detect(text: str, mixed_threshold: float = 0.2) -> LangResult:
    segs = [s for s in detect_segments(text) if s.letters > 0]
    if not segs:
        return LangResult("other", "latn", None, 0)
    weight: dict[str, int] = {}
    for s in segs:
        weight[s.primary] = weight.get(s.primary, 0) + s.letters
    total = sum(weight.values())
    ranked = sorted(weight.items(), key=lambda kv: -kv[1])
    top = ranked[0][0]
    minority = 1 - ranked[0][1] / total
    scripts = {s.script for s in segs}
    script: Script = next(iter(scripts)) if len(scripts) == 1 else "mixed"
    if minority >= mixed_threshold or _switches_language(segs, top):
        return LangResult("mixed", script, round(minority, 4), total)
    primary: Primary = top  # type: ignore[assignment]
    return LangResult(primary, script, round(minority, 4), total)
