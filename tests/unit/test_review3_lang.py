"""Review 3: translit index drift on 'İ'; langid Kazakh rule."""

from __future__ import annotations

import pytest

from uki.lang.langid import detect
from uki.lang.translit import latn_to_cyrl


@pytest.mark.parametrize(
    ("text", "expected"), [("İnternet bar", "Интернет бар"), ("İlim jaqsy", "Илим жақсы"), ("Ilim", "Илим")]
)
def test_dotted_capital_i_does_not_shift_indices(text: str, expected: str) -> None:
    assert latn_to_cyrl(text)[0] == expected


@pytest.mark.parametrize(
    "text",
    [
        "Вчера мы с Нұржаном ходили в кино, и это было очень интересно, потом пошли домой и долго разговаривали.",
        "Я сегодня встретил Әсел в магазине, она передавала тебе привет и просила перезвонить вечером.",
    ],
)
def test_russian_sentence_with_one_kazakh_name_is_ru(text: str) -> None:
    assert detect(text).primary == "ru"


def test_ukrainian_i_alone_is_not_kazakh() -> None:
    assert detect("Привіт, як справи? Я сьогодні йду до школи і буду там цілий день.").primary != "kk"


@pytest.mark.parametrize("text", ["Анам маған хат жазды.", "Сен қайдасың?", "Мен үйге бардым, сосын сабаққа кеттім."])
def test_short_kazakh_still_kk(text: str) -> None:
    assert detect(text).primary == "kk"


def test_latin_tie_is_not_kazakh() -> None:
    assert detect("Quick question: is it ok?").primary != "kk"
