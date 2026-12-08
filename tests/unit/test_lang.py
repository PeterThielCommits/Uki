import pytest
from hypothesis import given
from hypothesis import strategies as st

from uki.lang.langid import detect, detect_segments
from uki.lang.normalize import fold_punct, normalize_text
from uki.lang.translit import KK_SPECIAL, cyrl_to_latn, latn_to_cyrl

KZ = "Сәлеметсіз бе! Бүгін ауа райы жақсы, біз саябаққа барамыз."
RU = "Здравствуйте! Сегодня хорошая погода, мы идём в парк."


def test_normalize_keeps_kazakh_letters_and_user_typography() -> None:
    raw = "«Қазақ»  тілі — ‘әдемі’\u00a0тіл\u200b\r\n"
    out = normalize_text(raw)
    assert out == "«Қазақ» тілі — ‘әдемі’ тіл"
    assert fold_punct(out) == "\"Қазақ\" тілі - 'әдемі' тіл"


def test_normalize_composes_nfc() -> None:
    decomposed = "й"  # и + combining breve -> й
    assert normalize_text(decomposed) == "й"


def test_cyrl_to_latn_2021() -> None:
    assert cyrl_to_latn("Қазақстан") == "Qazaqstan"
    assert cyrl_to_latn("шұғыл") == "şūğyl"
    assert cyrl_to_latn("Әлібек") == "Älıbek"
    assert cyrl_to_latn("Щучинск") == "Ştşutşinsk"


def test_latn_to_cyrl_reports_ambiguity() -> None:
    text, ambiguous = latn_to_cyrl("Qazaqstan")
    assert text == "Қазақстан"
    assert ambiguous == 0
    _, amb = latn_to_cyrl("halyq")  # h -> һ or х
    assert amb == 1


@given(st.text(alphabet="аәбвгғдежзиқклмнңоөпрстуұүфһцчшыі ", max_size=40))
def test_round_trip_unambiguous_subset(s: str) -> None:
    back, amb = latn_to_cyrl(cyrl_to_latn(s))
    if amb == 0 and "и" not in s and "й" not in s:
        assert back == s


def test_kk_special_letters() -> None:
    assert set("әғқңөұүһі") <= KK_SPECIAL


@pytest.mark.parametrize(
    ("text", "primary", "script"),
    [
        (KZ, "kk", "cyrl"),
        (RU, "ru", "cyrl"),
        ("Qazaqstan — ädemı el, bız onda tūramyz.", "kk", "latn"),
        ("qalaisyn? men jaqsy, rahmet", "kk", "translit"),
        ("privet, kak dela? vse horosho, spasibo", "ru", "translit"),
        ("Hello, how are you doing today?", "other", "latn"),
    ],
)
def test_detect(text: str, primary: str, script: str) -> None:
    res = detect(text)
    assert (res.primary, res.script) == (primary, script)


def test_detect_mixed_document() -> None:
    res = detect(f"{KZ} {RU}")
    assert res.primary == "mixed"
    assert res.mixed_ratio is not None and 0.3 <= res.mixed_ratio <= 0.7


def test_detect_segments_labels_each_sentence() -> None:
    segs = detect_segments(f"{KZ} {RU}")
    assert [s.primary for s in segs] == ["kk", "kk", "ru", "ru"]


def test_detect_empty_is_other() -> None:
    assert detect("  123 !!! ").primary == "other"
