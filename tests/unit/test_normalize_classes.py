"""The character classes of normalize.py are spelled with escapes (invisible literals hide in review): pin them."""

from __future__ import annotations

import pytest

from uki.lang.normalize import fold_punct, normalize_text


@pytest.mark.parametrize("cp", [0x00A0, 0x2000, 0x2003, 0x200A, 0x202F, 0x205F, 0x3000, 0x09])
def test_exotic_spaces_collapse_to_one_space(cp: int) -> None:
    assert normalize_text(f"a{chr(cp)}{chr(cp)}b") == "a b"


@pytest.mark.parametrize("cp", [0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF])
def test_zero_width_characters_are_removed(cp: int) -> None:
    assert normalize_text(f"a{chr(cp)}b") == "ab"


@pytest.mark.parametrize("cp", [0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212])
def test_dashes_fold_to_hyphen_for_matching_only(cp: int) -> None:
    assert fold_punct(f"1{chr(cp)}2") == "1-2"
    assert chr(cp) in normalize_text(f"1{chr(cp)}2")  # storage keeps the user's typography


@pytest.mark.parametrize("cp", [0x200E, 0x2016, 0x2209, 0x1FFF, 0x2016])
def test_neighbours_of_the_ranges_are_untouched(cp: int) -> None:
    assert normalize_text(f"a{chr(cp)}b") == f"a{chr(cp)}b"
    assert fold_punct(f"a{chr(cp)}b") == f"a{chr(cp)}b"
