"""Token-friendly canonical form of a text for the model's tokenizer (Kazakh and Russian).

A byte-level BPE vocabulary is learned on clean text. A word that mixes scripts inside itself ("кiтап" with a Latin i,
"Қазaқстан" with a Latin a, "привeт" with a Latin e) no longer matches any learned piece: it falls apart into single
letters or bytes, which costs several times the tokens of the same word typed cleanly and teaches the model a spelling
nobody meant. Invisible characters (soft hyphen, zero-width space) split a word the same way.

`canonical_for_model` repairs exactly that and nothing else: NFC, invisible characters removed, and a word whose letters
come from two scripts gets its look-alike letters moved to the script of the rest of the word. It keeps case,
punctuation, spacing, emoji and spelling (the user's style is what the adapter learns), is idempotent, and leaves
every word it is not sure about alone: a word is rewritten only if the minority script consists of look-alikes only.

Train/serve parity: text must be canonicalised the same way when training and when generating, otherwise the adapter
meets spellings at run time that it never saw. `uki.train.masking.canonical_encode` wraps any encoder for both sides.
"""

from __future__ import annotations

import re
import unicodedata

from uki.lang.normalize import drop_zero_width

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)  # letters only: digits and "_" are neutral, so "3D" or "v2" are left alone
_SOFT_HYPHEN = "­"

# Letters that look the same in both scripts. Latin i / I are left out of the base table on purpose: the Kazakh і is
# their look-alike, but a Russian word with a stray Latin i has no look-alike letter, so they are used only in a text
# that has Kazakh letters in it (a Russian reader never types a Latin i inside a Cyrillic word, a Kazakh one does).
_LAT_TO_CYR = {
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х",
    "Y": "У", "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
}  # fmt: skip
_CYR_TO_LAT = {v: k for k, v in _LAT_TO_CYR.items()} | {"І": "I", "і": "i"}
_KK_ONLY = frozenset("әғқңөұүһӘҒҚҢӨҰҮҺ")
_TO_CYR_I = {"i": "і", "I": "І"}


def _is_latin(c: str) -> bool:
    return c.isascii() or "À" <= c <= "ɏ"


def _is_cyrillic(c: str) -> bool:
    return "Ѐ" <= c <= "ӿ"


def _repair_word(word: str, kazakh: bool) -> str:
    lat = [c for c in word if _is_latin(c)]
    cyr = [c for c in word if _is_cyrillic(c)]
    if not lat or not cyr or len(lat) + len(cyr) != len(word):
        return word  # one script, or a third script involved: nothing to repair, or not sure
    if len(cyr) > len(lat):  # a Cyrillic word with stray Latin look-alikes
        table = dict(_LAT_TO_CYR)
        if kazakh:
            table |= _TO_CYR_I
        if all(c in table for c in lat):
            return "".join(table.get(c, c) if _is_latin(c) else c for c in word)
    elif len(lat) > len(cyr) and all(c in _CYR_TO_LAT for c in cyr):  # a Latin word with stray Cyrillic look-alikes
        return "".join(_CYR_TO_LAT.get(c, c) if _is_cyrillic(c) else c for c in word)
    return word  # a tie is not evidence


def mixed_script_words(text: str) -> int:
    """How many words mix Latin and Cyrillic letters (a cheap health number for a corpus)."""
    n = 0
    for w in _WORD.findall(text):
        has_lat = any(_is_latin(c) for c in w)
        has_cyr = any(_is_cyrillic(c) for c in w)
        n += has_lat and has_cyr
    return n


def canonical_for_model(text: str) -> str:
    """The text the tokenizer should see: NFC, no invisible characters, no look-alike letters inside a word."""
    out = drop_zero_width(unicodedata.normalize("NFC", text)).replace(_SOFT_HYPHEN, "")
    kazakh = any(c in _KK_ONLY for c in out)
    return _WORD.sub(lambda m: _repair_word(m.group(), kazakh), out)
