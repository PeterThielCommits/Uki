"""The ASCII fast paths in `uki.pii.fold` must give exactly what the character-by-character originals gave."""

from __future__ import annotations

import unicodedata

from hypothesis import given, settings
from hypothesis import strategies as st

from uki.lang.normalize import fold_punct
from uki.pii import fold

_MARKS = frozenset({"Mn", "Me"})


def _is_digit_ref(ch: str) -> bool:
    return unicodedata.decimal(ch, None) is not None or unicodedata.normalize("NFKC", ch)[:1].isdigit()


def _dropped_ref(text: str) -> frozenset[int]:
    out: set[int] = set()
    after_digit = False
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        if cat in _MARKS and after_digit:
            out.add(i)
        elif cat != "Cf":
            after_digit = _is_digit_ref(ch)
    for m in fold._WIDE_SPACE.finditer(text):
        out.update(range(m.start() + fold._KEEP_SPACES, m.end()))
    return frozenset(out)


def _fold_char_ref(ch: str, is_homo: bool) -> str | None:
    if unicodedata.category(ch) == "Cf":
        return None
    if is_homo:
        return fold._HOMO[ch]
    if unicodedata.category(ch) == "Nd":
        return str(unicodedata.decimal(ch))
    return unicodedata.normalize("NFKC", fold_punct(ch))[:1] or ch


_ALPHABET = st.one_of(
    st.characters(max_codepoint=0x7F),  # the fast path, control characters included
    st.sampled_from(list("​‍️⃣̶­‮٣٤٥१२३１２３⁵①—–‑−«»әқңұіОоlI|З")),
    st.characters(min_codepoint=0x80, max_codepoint=0x2FFF),
)


@settings(max_examples=400, deadline=None)
@given(st.text(_ALPHABET, max_size=60))
def test_dropped_matches_reference(text: str) -> None:
    assert fold._dropped(text) == _dropped_ref(text)


@settings(max_examples=400, deadline=None)
@given(_ALPHABET, st.booleans())
def test_fold_char_matches_reference(ch: str, homo: bool) -> None:
    if homo and ch not in fold._HOMO:
        return  # the caller only flags look-alike positions
    assert fold._fold_char(ch, homo) == _fold_char_ref(ch, homo)


@settings(max_examples=300, deadline=None)
@given(_ALPHABET)
def test_is_digit_matches_reference(ch: str) -> None:
    assert fold._is_digit(ch) == _is_digit_ref(ch)
