"""Segment-level language/script id for ru / kk (Cyrillic, Latin-2021, informal translit) / other.

Deterministic, dependency-free heuristic baseline (no license risk, works offline on any tier).
Accuracy is measured in REPORTS/M2; a learned LID is a W2+ candidate [VERIFY licenses].
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from uki.core.types import Primary, Script
from uki.lang.translit import KK_SPECIAL

_KK_LATN_DIACRITICS = frozenset("äğñöūüşıÄĞÑÖŪÜŞ")
_SENT = re.compile(r"(?<=[.!?…])\s+|\n+")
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
_KK_TRANSLIT = frozenset(
    [
        "qalaisyn",
        "qalai",
        "kalaisyn",
        "kalay",
        "jaqsy",
        "jaksy",
        "rahmet",
        "raqmet",
        "salem",
        "salemetsiz",
        "men",
        "sen",
        "biz",
        "siz",
        "bar",
        "joq",
        "jok",
        "iya",
        "ia",
        "bugin",
        "erteng",
        "keshe",
        "qayda",
        "kayda",
        "nege",
        "bolady",
        "kerek",
        "jane",
        "emes",
        "qazir",
        "kazir",
    ]
)
_RU_TRANSLIT = frozenset(
    [
        "privet",
        "kak",
        "dela",
        "vse",
        "vsyo",
        "horosho",
        "khorosho",
        "spasibo",
        "poka",
        "chto",
        "eto",
        "ya",
        "ty",
        "my",
        "net",
        "da",
        "segodnya",
        "zavtra",
        "nu",
        "ochen",
        "tozhe",
        "tebya",
        "menya",
        "gde",
        "kogda",
        "pochemu",
        "ladno",
    ]
)
_EN_WORDS = frozenset(
    [
        "the",
        "and",
        "you",
        "are",
        "how",
        "is",
        "to",
        "of",
        "doing",
        "today",
        "hello",
        "what",
        "this",
        "that",
        "with",
        "for",
        "have",
    ]
)


@dataclass(frozen=True)
class LangResult:
    primary: Primary
    script: Script
    mixed_ratio: float | None = None
    letters: int = 0


_KK_ONLY = KK_SPECIAL - frozenset("іІ")  # і is also Ukrainian / Belarusian: not Kazakh evidence on its own
_KK_LETTERS_SURE = 2  # one ә/ұ/қ is a Kazakh name in a Russian sentence ("с Нұржаном"), two are Kazakh text


def _letters(text: str) -> tuple[int, int, int]:
    cyr = sum(1 for c in text if "Ѐ" <= c <= "ӿ")
    lat = sum(1 for c in text if c.isalpha() and (c.isascii() or c in _KK_LATN_DIACRITICS))
    kk = sum(1 for c in text if c in _KK_ONLY)
    return cyr, lat, kk


def _detect_cyrillic(words: list[str], kk_letters: int, cyr: int) -> Primary:
    if kk_letters >= _KK_LETTERS_SURE and kk_letters / max(cyr, 1) >= 0.01:
        return "kk"
    kk_hits = sum(w in _KK_CYR_WORDS for w in words) + kk_letters  # a single Kazakh letter still leans kk
    ru_hits = sum(w in _RU_CYR_WORDS for w in words)
    return "kk" if kk_hits > ru_hits else "ru"


def _detect_latin(text: str, words: list[str]) -> tuple[Primary, Script]:
    if any(c in _KK_LATN_DIACRITICS for c in text):
        return "kk", "latn"
    scores = {
        "kk": sum(w in _KK_TRANSLIT for w in words) + 0.5 * sum("q" in w for w in words),
        "ru": float(sum(w in _RU_TRANSLIT for w in words)),
        "other": float(sum(w in _EN_WORDS for w in words)),
    }
    best = max(("other", "ru", "kk"), key=lambda k: scores[k])  # a tie is not evidence for kk
    if scores[best] == 0 or best == "other":
        return "other", "latn"
    return ("kk" if best == "kk" else "ru"), "translit"


def detect_one(text: str) -> LangResult:
    cyr, lat, kk = _letters(text)
    words = [w.lower() for w in _WORD.findall(text)]
    if cyr + lat == 0:
        return LangResult("other", "latn", None, 0)
    if cyr >= lat:
        return LangResult(_detect_cyrillic(words, kk, cyr), "cyrl", None, cyr + lat)
    primary, script = _detect_latin(text, words)
    return LangResult(primary, script, None, cyr + lat)


def detect_segments(text: str) -> list[LangResult]:
    parts = [p for p in _SENT.split(text) if p.strip()]
    return [detect_one(p) for p in parts]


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
    if minority >= mixed_threshold:
        return LangResult("mixed", script, round(minority, 4), total)
    primary: Primary = top  # type: ignore[assignment]
    return LangResult(primary, script, round(minority, 4), total)
