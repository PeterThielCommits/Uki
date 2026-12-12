"""Kazakh typed on a Russian keyboard: evidence for langid when the text has no Kazakh letters (ADR-0033, risk R39).

A real class chat writes most Kazakh without ә/ғ/қ/ң/ө/ұ/ү/һ/і: the letters go to the nearest Russian key, and і goes
to ы (90 % of і-words there) or и. Such text has no letter evidence, so the old detector fell back to Russian.

Two kinds of evidence, both written by hand (not taken from any user's chat):
- common Kazakh words, generated in their keyboard forms (і → ы and і → и) from the Kazakh spelling below;
- a few Kazakh endings that are rare at the end of Russian words, on words of at least five letters. Endings that
  collide with Russian inflection are left out on purpose: -ады (сады), -еды (победы), -дым (молодым), -дим (видим),
  -ган (орган), -лар (доллар), -тары (гитары).
Words that are also common Russian words (не, да, а, ага, мама, ой, ау, го, уй) are not in the list, nor the endings
-гой (другой) and -теги (хэштеги).
"""

from __future__ import annotations

import re

_KAZAKH = (  # noqa: SIM905 - one readable word list
    # pronouns and their cases
    "мен сен ол біз сіз олар сендер сіздер менде сенде бізде сізде оларда маған саған оған бізге сізге оларға "
    "менің сенің оның біздің сіздің олардың мені сені оны бізді сізді өзім өзің өзі "
    # particles, conjunctions, question words
    "және деп ғой ғана тағы де ма ме ба бе па пе ше ші емес екен еді едім шығар мүмкін әрине рас шын "
    "қалай қандай қайда қайдан қашан неге неше нешеде қанша кім кімге кімнің ешкім ештеңе бәрі барлығы "
    # yes / no / politeness / greetings
    "иә ия иа жоқ бар рахмет рақмет жарайды жақсы дұрыс сау сәлем салем сәлеметсіз сәлеметсіздер сәлеметсізбе "
    "кешіріңіз кешір құтты болыңдар жолың жолыңыз қош келдің келдіңіз жарайсың жарайсыңдар ойбай ойбой ұят "
    # people at school and home
    "апай апа ағай әке шеше бала балалар қыздар ұлдар сынып сыныпта сыныпқа мектеп мектепте мектепке "
    "үйде үйге үйден сабақ сабаққа сабақта тапсырма баға бағалар достар досым жаным "
    # time
    "бүгін ертең кеше қазір енді сосын кейін әлі ерте сағат күн апта ертеңгі бүгінгі кешегі "
    # frequent verbs
    "болды болады болсын бол керек келді келдім келдік келемін келеміз кетті кеттім кеттік барамын барамыз барасың "
    "барасыңдар бардым айтты айттым айтам айтшы жаздым жазып жазамын жібер жіберші жібердім жіберемін бітті біттім "
    "білмеймін білемін білесің білмедім түсіндім түсінбедім отырмын отырмыз жатырмын жатыр тұрмын көрдім көрдің "
    "алдым алдың бердім берші істедім істеп шықтық шықтым кірдім қайтамыз тұрамыз"
).split()

_FOLD = str.maketrans("әғқңөұүһ", "агкноуух")
# folded forms that are common Russian words (еді → "еды" food, бары → "бары" bars); checked against the Russian
# Belebele vocabulary, where the remaining overlaps (де, ма, па, сен, али, бар) occur only inside names
_RU_COLLISIONS = frozenset({"еды", "бары"})
KEYBOARD_WORDS: frozenset[str] = (
    frozenset(
        form for w in _KAZAKH for form in (w.translate(_FOLD).replace("і", "ы"), w.translate(_FOLD).replace("і", "и"))
    )
    - _RU_COLLISIONS
)
# genitive (-ның/-дың/-тың with і typed as ы), locative-attributive, plural/polite person endings, 1st person
_ENDINGS = re.compile(
    r"(?:нын|дын|тын|ндагы|дагы|тагы|ндеги|деги|ындар|ыныз|иниз|ызбен|избен|сындар|мыз|быз|пыз|мын|пын|бын|дык|тык)$"
)
_MIN_ENDING_WORD = 5


def keyboard_hits(words: list[str]) -> int:
    """Kazakh evidence among lower-case words that carry no Kazakh letters: dictionary words plus Kazakh endings."""
    hits = 0
    for w in words:
        if w in KEYBOARD_WORDS or (len(w) >= _MIN_ENDING_WORD and _ENDINGS.search(w)):
            hits += 1
    return hits


def kazakh_words() -> tuple[str, ...]:
    """The hand-written list of frequent Kazakh words in their correct spelling (seed vocabulary for ADR-0034)."""
    return tuple(_KAZAKH)
