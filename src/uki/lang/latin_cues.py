"""Word-level evidence for Latin-script text: Kazakh translit vs Russian translit vs English.

Three kinds of evidence, all from grammar rather than from any evaluation corpus (M2 tunes on its dev split only):
function words (closed classes: pronouns, postpositions, conjunctions, copulas), inflectional endings (Kazakh
agglutinative case/plural/past-participle suffixes vs Russian adjective/verb/plural endings) and letter cues
(`q` without `u` is Kazakh; `zh`/`kh`/`sch`, `ya`/`yu` are Russian romanisation; `th`/`wh` are English).
Real chat Kazakh is also typed with `zh`/`kh` ("zhaksy"), so letter cues weigh less than words and endings.
"""

from __future__ import annotations

import re


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


KK_FUNCTION = _words(
    "men sen ol biz siz olar bul osy sol mynau anau bir ozi ozin oz ozim ozinin ozderi ozine "
    "jane nemese biraq alaida sebebi ushin turaly arqyly arkyly boiynsha boyinsha keiin dein deyin sondai mundai "
    "dep degen edi eken bolyp boldy bolady bolsa bolu bolgan bolatyn emes kerek jok joq bar iia ia "
    "qalaisyn qalai kalaisyn kalay jaqsy jaksy zhaksy rahmet raqmet rakhmet salem salemetsiz "
    "bugin erteng keshe qayda kayda qaida kaida nege qazir kazir kim ne qashan kashan qandai kandai "
    "kop koptegen az tek ten ari endi tagy taghy barlyq barlyk barlygy eshqandai eshkandai ar har"
)
RU_FUNCTION = _words(
    "i v vo na ne s so po k ko iz za ot do u o ob dlya pri pro bez mezhdu cherez posle pered nad pod "
    "chto kak eto tak no ili uzhe byl byla bylo byli budet budut est mozhet takzhe tozhe "
    "kotoryy kotoraya kotoroe kotoroye kotorye kotorykh ego ee yeyo ikh on ona ono oni ya ty my vy "
    "ochen bolee menee chem tolko esli gde kogda sebya svoy svoi vse vsego vsekh odnako chtoby etot eta eti etogo "
    "privet dela vsyo horosho khorosho spasibo poka net da segodnya zavtra nu tebya menya pochemu ladno "
    "mne nam vam im emu ey nikh nego neyo nee tam tut zdes togda potom seychas teper"
)
EN_FUNCTION = _words(
    "the of and to in is was for that with as by it are be from at or an his her their which has have had "
    "were been not this they he she but also its more one can will would there who after into than other "
    "about when most some these all new first time people many you how doing today hello what our we "
    "could should may might such through between during because while where"
)

# Endings (checked on words of >= 5 letters, longest first). Kazakh: plural, genitive, ablative, locative-adjective,
# past participle, converb, 3rd-person past; Russian: adjective, plural, reflexive, noun-forming endings.
KK_ENDINGS = (
    "lardyn", "lerdin", "dardyn", "derdin", "tardyn", "terdin", "dagy", "degi", "tagy", "tegi", "ndagy", "ndegi",
    "lar", "ler", "dar", "der", "tar", "ter", "nyn", "nin", "dyn", "din", "tyn", "tin", "dan", "den", "tan",
    "ten", "nan", "nen", "gan", "gen", "qan", "ken", "ydy", "idi", "yp", "ip", "lyq", "lik", "dyq", "dik", "maq",
    "mek", "uga", "uge", "ga", "ge", "qa", "dy", "ty", "ny", "sy", "atyn", "etin", "ady",
)  # fmt: skip
RU_ENDINGS = (
    "tsya", "tsa", "ogo", "ego", "omu", "emu", "aya", "yaya", "oye", "oe", "iye", "ie", "ykh", "ikh", "ymi", "imi",
    "ami", "yami", "nyy", "nyye", "skiy", "skaya", "skoe", "ovat", "ivat", "yut", "yat", "ost", "eniya", "enie",
    "aniya", "anie", "iy", "yy", "oy", "ey", "ov", "ev", "ut", "et", "it", "at",
)  # fmt: skip
_KK_END = tuple(sorted(KK_ENDINGS, key=len, reverse=True))
_RU_END = tuple(sorted(RU_ENDINGS, key=len, reverse=True))
# Endings both languages produce through their own romanisation; they are evidence for neither.
_SHARED_END = frozenset({"et", "at", "it", "ut", "ten", "den", "ny", "dy", "ty", "ie"})

_KK_LETTERS = re.compile(r"q(?!u)|^j[aeiouy]|[aeiouy]j[aeiouy]|gh")
_RU_LETTERS = re.compile(r"zh|kh|sch|shch|ts|ya|yu|yo")
_EN_LETTERS = re.compile(r"^th|^wh|tion$|ing$|ough|ight|ness$|ment$|ly$|w")

_W_FUNCTION, _W_ENDING, _W_LETTER = 1.0, 0.5, 0.3


def _ending(word: str, endings: tuple[str, ...]) -> str | None:
    if len(word) < 5:
        return None
    return next((e for e in endings if word.endswith(e) and len(word) - len(e) >= 3), None)


def word_scores(word: str) -> dict[str, float]:
    """Evidence one lower-cased Latin word gives for kk / ru / other (English)."""
    s = {"kk": 0.0, "ru": 0.0, "other": 0.0}
    if word in KK_FUNCTION:
        s["kk"] += _W_FUNCTION
    if word in RU_FUNCTION:
        s["ru"] += _W_FUNCTION
    if word in EN_FUNCTION:
        s["other"] += _W_FUNCTION
    if any(word in lex for lex in (KK_FUNCTION, RU_FUNCTION, EN_FUNCTION)):
        return s  # a closed-class word is decided by its class, not by its letters
    kk_end, ru_end = _ending(word, _KK_END), _ending(word, _RU_END)
    if kk_end and kk_end not in _SHARED_END:
        s["kk"] += _W_ENDING
    if ru_end and ru_end not in _SHARED_END:
        s["ru"] += _W_ENDING
    s["kk"] += _W_LETTER * min(len(_KK_LETTERS.findall(word)), 2)
    s["ru"] += _W_LETTER * min(len(_RU_LETTERS.findall(word)), 2)
    s["other"] += _W_LETTER * min(len(_EN_LETTERS.findall(word)), 2)
    return s


def latin_scores(words: list[str]) -> dict[str, float]:
    total = {"kk": 0.0, "ru": 0.0, "other": 0.0}
    for w in words:
        for k, v in word_scores(w).items():
            total[k] += v
    return total
