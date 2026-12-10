"""Latin-script language id: Kazakh / Russian informal translit vs English, from morphology and function words.

Sentences are hand-written (not Belebele), so they do not leak the M2 test sample."""

import pytest

from uki.lang.langid import detect, detect_segments

KK_TRANSLIT = [
    "Bizdin auyldagy mektepte balalar koktemde agash otyrgyzdy.",
    "Ol kitaptardy kitaphanadan alyp, uige qaitty.",
    "Ertengi jinalysqa barlyq qyzmetkerler qatysuy kerek.",
    "Men sagan keshe telefon shaldym, biraq sen jauap bermedin.",
    "Qalada jana kopir salynyp jatyr.",
    "Studentter emtihanga dainyndalyp jatyr.",
]
RU_TRANSLIT = [
    "Vchera my khodili v kino s druzyami, film byl ochen interesnyy.",
    "Ya ne znayu, kogda on vernetsya iz komandirovki.",
    "Pozhaluysta, otprav mne dokumenty do pyatnitsy.",
    "Na proshloy nedele v gorode otkryli novuyu biblioteku.",
    "Studenty gotovyatsya k ekzamenam uzhe tretiy den.",
    "Ona skazala, chto pridet pozzhe obychnogo.",
]
EN = [
    "The committee approved the new budget after a long discussion.",
    "She quickly realized that the question was more difficult than expected.",
    "Our team will present the results at the conference next week.",
    "Quantum computers could change how we think about encryption.",
]


@pytest.mark.parametrize("text", KK_TRANSLIT)
def test_kazakh_translit_without_greeting_words(text: str) -> None:
    r = detect(text)
    assert (r.primary, r.script) == ("kk", "translit"), r


@pytest.mark.parametrize("text", RU_TRANSLIT)
def test_russian_translit(text: str) -> None:
    r = detect(text)
    assert (r.primary, r.script) == ("ru", "translit"), r


@pytest.mark.parametrize("text", EN)
def test_english_stays_other(text: str) -> None:
    assert detect(text).primary == "other"


def test_short_chat_messages_still_work() -> None:
    assert detect("qalaisyn").primary == "kk"
    assert detect("privet kak dela").primary == "ru"
    assert detect("hello how are you").primary == "other"


def test_sentence_split_after_closing_quotes() -> None:
    segs = detect_segments('Олар ешқандай ауруларды тасымалдамағанымен, ашу келтіруі мүмкін.""" Они зашифрованы, что делает слежку сложнее.')
    assert [s.primary for s in segs] == ["kk", "ru"]
    segs = detect_segments("Ол келді.» Потом ушёл.")
    assert len(segs) == 2


def test_a_whole_confident_sentence_in_another_language_makes_the_text_mixed() -> None:
    kk = "Ол өзі туралы 1998 жылғы кітапта жазды."
    ru = ("Несмотря на то, что после наводнения уровень воды поднимется только на несколько футов, власти "
          "надеются, что этого будет достаточно для восстановления песчаных отмелей ниже по течению.")  # fmt: skip
    assert detect(f"{kk} {ru}").primary == "mixed"


def test_a_kazakh_name_in_a_russian_text_is_not_mixed() -> None:
    assert detect("Мы встретились с Нұржаном возле университета. Потом пошли в кафе и долго говорили.").primary == "ru"
