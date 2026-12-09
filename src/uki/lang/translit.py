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


def cyrl_to_latn(text: str) -> str:
    return "".join(_match_case(ch, _C2L.get(ch.lower(), ch)) for ch in text)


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
