"""Kazakh Cyrillic <-> Latin (April 2021 alphabet, SOURCES S-13; native review pending, Q8).

Latin -> Cyrillic is lossy: `i` (и/й), `h` (һ/х), `ts` (ц/т+с) and `io/iu/ia` (ё/ю/я vs и+vowel)
are ambiguous. We never guess silently: the number of ambiguous decisions is returned.
"""

from __future__ import annotations

KK_SPECIAL = frozenset("әғқңөұүһіӘҒҚҢӨҰҮҺІ")

_C2L = {
    "а": "a", "ә": "ä", "б": "b", "в": "v", "г": "g", "ғ": "ğ", "д": "d", "е": "e", "ё": "io",
    "ж": "j", "з": "z", "и": "i", "й": "i", "к": "k", "қ": "q", "л": "l", "м": "m", "н": "n",
    "ң": "ñ", "о": "o", "ө": "ö", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ұ": "ū",
    "ү": "ü", "ф": "f", "х": "h", "һ": "h", "ц": "ts", "ч": "tş", "ш": "ş", "щ": "ştş", "ъ": "",
    "ы": "y", "і": "ı", "ь": "", "э": "e", "ю": "iu", "я": "ia",
}  # fmt: skip

# longest-first Latin tokens -> (Cyrillic, is_ambiguous)
_L2C: tuple[tuple[str, str, bool], ...] = (
    ("ştş", "щ", True), ("tş", "ч", True), ("ts", "ц", True), ("io", "ё", True), ("iu", "ю", True),
    ("ia", "я", True), ("ä", "ә", False), ("ğ", "ғ", False), ("ñ", "ң", False), ("ö", "ө", False),
    ("ū", "ұ", False), ("ü", "ү", False), ("ş", "ш", False), ("ı", "і", False), ("i", "и", True),
    ("h", "һ", True), ("a", "а", False), ("b", "б", False), ("v", "в", False), ("g", "г", False),
    ("d", "д", False), ("e", "е", False), ("j", "ж", False), ("z", "з", False), ("k", "к", False),
    ("q", "қ", False), ("l", "л", False), ("m", "м", False), ("n", "н", False), ("o", "о", False),
    ("p", "п", False), ("r", "р", False), ("s", "с", False), ("t", "т", False), ("u", "у", False),
    ("f", "ф", False), ("y", "ы", False),
)  # fmt: skip


def _match_case(src: str, out: str) -> str:
    if not out or not src[:1].isupper():
        return out
    return out[0].upper() + out[1:]


def _caps_word(text: str, i: int) -> bool:
    """An upper-case letter next to another upper-case letter: an all-caps word ("ЦЕНТР" -> "TSENTR", not "TsENTR")."""
    return any(0 <= j < len(text) and text[j].isalpha() and text[j].isupper() for j in (i - 1, i + 1))


def cyrl_to_latn(text: str) -> str:
    out = []
    for i, ch in enumerate(text):
        lat = _match_case(ch, _C2L.get(ch.lower(), ch))
        out.append(lat.upper() if ch.isupper() and _caps_word(text, i) else lat)
    return "".join(out)


def latn_to_cyrl(text: str) -> tuple[str, int]:
    out: list[str] = []
    ambiguous = 0
    i = 0
    lower = "".join(c.lower()[:1] for c in text)  # one char per char: "İ".lower() is two ("i̇") and shifts indices
    while i < len(text):
        for lat, cyr, amb in _L2C:
            if lower.startswith(lat, i):
                out.append(_match_case(text[i], cyr))
                ambiguous += int(amb)
                i += len(lat)
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out), ambiguous


# Informal keyboard Latin (Russian-style digraphs, Kazakh without diacritics) -> Cyrillic. A best-effort reading for
# query expansion only (RAG ORs it with the other readings); never used to rewrite a user's text.
_INFORMAL_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("shch", "щ"), ("sch", "щ"), ("sh", "ш"), ("ch", "ч"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"),
    ("ya", "я"), ("yu", "ю"), ("yo", "ё"), ("ye", "е"),  # Yelena, poyezd, krasnyye
)  # fmt: skip
_INFORMAL_SINGLE = {
    "a": "а", "b": "б", "c": "ц", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и", "j": "ж", "k": "к",
    "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в",
    "w": "у", "x": "кс", "z": "з",
}  # fmt: skip
_VOWELS = frozenset("aeiouy")


def informal_latn_to_cyrl(text: str) -> str:
    """`shkola` -> `школа`, `novyy` -> `новый`, `kitaptardy` -> `китаптарды`, `jaqsy` -> `жақсы`."""
    out: list[str] = []
    lower = "".join(c.lower()[:1] for c in text)
    i = 0
    while i < len(text):
        for lat, cyr in _INFORMAL_DIGRAPHS:
            if lower.startswith(lat, i):
                out.append(_match_case(text[i], cyr))
                i += len(lat)
                break
        else:
            ch = lower[i]
            if ch == "y":
                cyr = "й" if i > 0 and lower[i - 1] in _VOWELS else "ы"
            else:
                cyr = _INFORMAL_SINGLE.get(ch, text[i]) if ch.isascii() else text[i]
            out.append(_match_case(text[i], cyr) if cyr != text[i] else cyr)
            i += 1
    return "".join(out)
