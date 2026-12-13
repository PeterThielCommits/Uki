"""uki.lab.kk_corpus: cleaning, the quality filter, passage cutting, the leak barrier and the poem-level split."""

from __future__ import annotations

from uki.lab.kk_corpus import Quality, ShingleIndex, abai_split, clean_text, doc_hash, passages, reject_reason

KK = (
    "Қазақстан Республикасы — Шығыс Еуропа мен Орталық Азияда орналасқан мемлекет. Елдің астанасы — Астана қаласы. "
    "Қазақ халқының ғасырлар бойы жинаған мәдени мұрасы өте бай, ән мен күй, жыр мен дастан ұрпақтан ұрпаққа жетті. "
    "Абай Құнанбайұлы қазақ әдебиетінің негізін салған ұлы ақын, ойшыл әрі композитор болды. "
    "Оның қара сөздері мен өлеңдері бүгінгі күні де өзектілігін жоғалтқан жоқ, мектепте оқытылады. "
)
RU = (
    "Российская Федерация — государство в Восточной Европе и Северной Азии. Столица страны — город Москва. "
    "Культурное наследие народов страны очень богато: музыка, литература, архитектура и театр известны во всём мире. "
) * 3


def test_clean_text_drops_markup_urls_and_control_chars() -> None:
    raw = "Сөз\r\n|кесте|жолы|\nhttps://example.kz/a бет\x00\n\n\n\nСоңы"
    assert clean_text(raw) == "Сөз\nбет\n\nСоңы"


def test_quality_accepts_kazakh_prose() -> None:
    assert reject_reason(clean_text(KK * 2)) is None


def test_quality_rejects_russian_as_not_kazakh() -> None:
    assert reject_reason(clean_text(RU)) == "not_kazakh"


def test_quality_accepts_russian_when_kazakh_letters_not_required() -> None:
    assert reject_reason(clean_text(RU), Quality(min_kk_special=0.0)) is None


def test_quality_rejects_latin_short_and_repetitive_text() -> None:
    assert reject_reason("Қазақ " * 10) == "too_short"
    assert reject_reason(("English text about nothing. " * 40) + "ә") == "not_cyrillic"
    assert reject_reason(clean_text(("қазақ " * 120 + "\n") * 6)) in {"repeated_lines", "repetitive"}


def test_quality_rejects_text_with_pii() -> None:
    assert reject_reason(clean_text(KK * 2 + " Хабарласу: aibek.nurlan@example.com")) == "pii"


def test_passages_end_on_sentence_boundaries_and_respect_the_cap() -> None:
    ps = passages(KK * 3, 400, min_chars=100)
    assert ps and all(len(p) <= 400 for p in ps)
    assert all(p.endswith(".") for p in ps)


def test_passages_cut_an_overlong_sentence_at_a_space() -> None:
    ps = passages("сөз " * 400, 300, min_chars=50)
    assert all(len(p) <= 300 for p in ps) and all(not p.startswith(" ") for p in ps)


def test_shingle_index_flags_a_shared_six_gram_and_ignores_case_and_punctuation() -> None:
    idx = ShingleIndex()
    idx.add("Абай Құнанбайұлы қазақ әдебиетінің негізін салған ұлы ақын")
    assert idx.hits("Мұнда: абай құнанбайұлы, қазақ әдебиетінің негізін салған ұлы жан") >= 1
    assert idx.hits("Мүлде басқа мәтін, бірде-бір ортақ сөз тізбегі жоқ, сондықтан жауап нөл болады") == 0


def test_shingle_index_short_text_never_hits() -> None:
    idx = ShingleIndex()
    idx.add("бір екі үш төрт бес алты жеті")
    assert idx.hits("бір екі үш") == 0


def test_doc_hash_ignores_case_and_whitespace_only() -> None:
    assert doc_hash("Бір  Екі\nҮш") == doc_hash("бір екі үш")
    assert doc_hash("бір екі үш") != doc_hash("бір екі төрт")


def test_abai_split_is_disjoint_deterministic_and_seeded() -> None:
    poems = [f"өлең {i} " * 20 for i in range(40)]
    tr, te = abai_split(poems, 42)
    assert set(tr).isdisjoint(te) and len(tr) + len(te) == 40 and len(te) == 12
    assert abai_split(poems, 42) == (tr, te)
    assert abai_split(poems, 7)[1] != te


def test_benches_are_registered_and_explicit() -> None:
    from uki import cli

    for suite in ("kk-corpus", "kk-cpt", "kk-native", "kk-tokenizer"):
        assert (cli.ROOT / "benchmarks" / cli.SUITES[suite]).is_file()
        assert suite not in cli.ALL  # they download corpora (and kk-cpt needs torch and an hour of CPU)
