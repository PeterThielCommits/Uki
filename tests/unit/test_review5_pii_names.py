"""Review 5: known names in every case form, one surrogate per contact, no damage to other words."""

import unicodedata

import pytest

_NAMES = ("Андрей", "Игорь", "Сергей", "Павел", "Роман", "Артём", "Нұржан", "Айдос", "Анна")


def _ctx():
    from uki.pii.scrub import ScrubContext

    return ScrubContext(author_role="user", salt=b"s" * 16, known_other_names=_NAMES)


@pytest.mark.parametrize("form", ["Андрея", "Андреем", "Игоря", "Игорю", "Игорем", "Сергея", "Сергею", "Павла",
                                  "Анны", "Анной", "Анне", "Нұржанға", "Нуржана", "Айдосқа", "Роману"])  # fmt: skip
def test_declined_known_name_is_scrubbed(form: str) -> None:
    from uki.pii.scrub import scrub

    out = scrub(f"вчера видел {form} у дома", _ctx()).text
    assert form not in out and out.startswith("вчера видел ") and out.endswith(" у дома")


@pytest.mark.parametrize("word", ["романтика", "Павлодар", "Аннотация", "Андреевич"])
def test_words_that_start_like_a_name_are_kept(word: str) -> None:
    from uki.pii.scrub import scrub

    assert scrub(word, _ctx()).text == word


def test_one_surrogate_per_contact_in_every_case_form() -> None:
    from uki.pii.scrub import scrub

    for forms in (("Артём", "Артёма", "Артёмом"), ("Нұржан", "Нұржана", "Нуржанға"), ("Андрей", "Андрея")):
        assert len({scrub(f, _ctx()).text for f in forms}) == 1, forms


@pytest.mark.parametrize("text", [unicodedata.normalize("NFD", "Артём"), unicodedata.normalize("NFD", "Андрей"),
                                  "Aйдос"])  # fmt: skip  # decomposed letters; a Latin A inside a Cyrillic name
def test_name_typed_decomposed_or_with_a_latin_lookalike_is_scrubbed(text: str) -> None:
    from uki.pii.scrub import scrub

    out = scrub(text + " пришёл", _ctx()).text
    assert out.endswith(" пришёл") and unicodedata.normalize("NFC", text) not in unicodedata.normalize("NFC", out)
    assert not any(unicodedata.category(c) == "Mn" for c in out)  # no dangling combining mark left behind
