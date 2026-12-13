"""uki.lang.tokprep: repair what shatters a word for the tokenizer, and nothing else."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.lang.tokprep import canonical_for_model, mixed_script_words
from uki.train.masking import canonical_encode

LAT_A, LAT_E, LAT_O, LAT_I = "a", "e", "o", "i"  # Latin look-alikes, spelled out so the source stays readable


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        (f"Қаз{LAT_A}қстан", "Қазақстан"),  # Latin a inside a Kazakh word
        (f"прив{LAT_E}т мир", "привет мир"),
        (f"M{LAT_O}сква".replace("M", "М"), "Москва"),  # the Cyrillic М with a Latin o
        (f"{LAT_O}қыдым к{LAT_I}тап", "оқыдым кітап"),  # a Kazakh text: Latin i is the Kazakh і
        ("Mos\u0441ow", "Moscow"),  # a Latin word with a stray Cyrillic с
        ("со­фт", "софт"),  # soft hyphen
        ("при​вет", "привет"),  # zero-width space
        ("é", "é"),  # NFC
    ],
)
def test_repairs(raw: str, clean: str) -> None:
    assert canonical_for_model(raw) == clean


@pytest.mark.parametrize(
    "text",
    [
        "Hello мир",
        "ОК OK",
        "Wi-Fi 3D v2",
        "iPhone 15",
        "привет, мир!",
        "Қазақстан — біздің елім",
        "Pro",
        f"прив{LAT_I}т",  # no Kazakh letter anywhere: a Latin i is not a Kazakh і, the word is left alone
        "Хаbаr",  # the Latin b and r have no Cyrillic look-alike: not sure, so not touched
        "«ёлочки» — и тире…  два пробела",
        "👨‍👩‍👧 привет",
        "",
        "   ",
    ],
)
def test_leaves_alone(text: str) -> None:
    assert canonical_for_model(text) == text


def test_tie_is_not_evidence() -> None:
    assert canonical_for_model("Cа") == "Cа"  # one Latin, one Cyrillic letter: nothing says which is the typo


def test_style_survives() -> None:
    text = "Привет!!!  как дела???  ))) ПРИВЕТ\n\nқалайсың 😂"
    assert canonical_for_model(text) == text


@settings(max_examples=300, deadline=None)
@given(st.text(max_size=80))
def test_idempotent_and_never_longer(text: str) -> None:
    once = canonical_for_model(text)
    assert canonical_for_model(once) == once
    assert len(once) <= len(unicode_nfc(text))
    assert mixed_script_words(once) <= mixed_script_words(text)


def unicode_nfc(text: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFC", text)


def test_mixed_script_words_counts() -> None:
    assert mixed_script_words(f"Қаз{LAT_A}қстан и привет, Hello") == 1


class _ToyBpe:
    """A stand-in for a byte-level BPE trained on clean text: longest known piece first, unknown letters cost bytes."""

    def __init__(self, clean: str) -> None:
        self.pieces = {w[:i] for w in clean.split() for i in range(1, len(w) + 1)} | {w for w in clean.split()}

    def __call__(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            i = 0
            while i < len(word):
                j = max((j for j in range(i + 1, len(word) + 1) if word[i:j] in self.pieces), default=None)
                if j is None:
                    ids.extend(word[i].encode("utf-8"))  # one id per byte of an unknown letter
                    i += 1
                else:
                    ids.append(hash(word[i:j]) & 0xFFFF)
                    i = j
        return ids


def test_canonical_encode_cuts_tokens_on_shattered_words() -> None:
    clean = "Қазақстан Республикасы кітап оқыдым привет мир Москва"
    broken = f"Қаз{LAT_A}қстан Республикасы к{LAT_I}тап {LAT_O}қыдым прив{LAT_E}т мир М{LAT_O}сква"
    toy = _ToyBpe(clean)
    assert len(toy(broken)) > len(toy(clean))
    assert toy(clean) == toy(canonical_for_model(broken))
    assert len(canonical_encode(toy)(broken)) == len(toy(clean))
