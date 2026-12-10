"""Labeled PII evaluation corpus (synthetic). Carrier phrases are disjoint from synth/world templates.

Each item: text + gold spans. Subsets: `positive` (ru/kk/mixed), `adversarial`, `negative` (no PII).
KZ carriers: [Q8: pending native review].
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from uki.synth.numbers import make_api_key, make_card, make_iban_kz, make_iin, make_otp, make_password, make_phone_kz

CARRIERS = {
    "ru": ("Слушай, вот {v}, только никому", "Запиши себе: {v}", "Как договаривались — {v}", "{v} — это на всякий случай",
           "Держи {v} и не теряй", "Напоминаю: {v}"),
    "kk": ("Тыңда, міне {v}, ешкімге айтпа", "Жазып ал: {v}", "Келіскендей — {v}", "{v} — қажет болса",
           "Ал {v}, жоғалтпа", "Еске саламын: {v}"),
}  # fmt: skip
PREFIX = {
    "card": {"ru": ("карта ", "номер карты ", "карточка "), "kk": ("карта ", "карта нөмірі ", "картам ")},
    "iin": {"ru": ("ИИН ", "иин: ", "мой ИИН "), "kk": ("ЖСН ", "жсн: ", "менің ЖСН-ім ")},
    "iban": {"ru": ("IBAN ", "счёт ", "реквизиты "), "kk": ("IBAN ", "шот ", "деректеме ")},
    "phone": {"ru": ("тел. ", "номер ", "звони "), "kk": ("тел. ", "нөмір ", "қоңырау шал ")},
    "email": {"ru": ("почта ", "e-mail ", "пиши "), "kk": ("пошта ", "e-mail ", "жаз ")},
    "password": {"ru": ("пароль: ", "пароль ", "пароль от вайфая "), "kk": ("құпия сөз: ", "құпия сөзі ", "пароль: ")},
    "api_key": {"ru": ("ключ ", "токен ", "api "), "kk": ("кілт ", "токен ", "api ")},
    "otp": {"ru": ("код из смс ", "код подтверждения ", "смс-код "), "kk": ("смс код ", "растау коды ", "код ")},
}  # fmt: skip
NEG = {
    "ru": ("В {y} году мы купили {n} билетов по {p} тенге.", "Встреча {d} в {t}, кабинет {r}.",
           "Заказ №{o} доставят через {n} дней.", "Температура была {n} градусов, давление {r} мм.",
           "Страница {r}, задача {n}, ответ {p}."),
    "kk": ("{y} жылы {n} билет {p} теңгеден сатып алдық.", "Кездесу {d} күні {t}, {r}-кабинет.",
           "№{o} тапсырыс {n} күнде жеткізіледі.", "{r}-бет, {n}-есеп, жауабы {p}."),
}  # fmt: skip
GEN = {"card": make_card, "iin": make_iin, "iban": make_iban_kz, "phone": make_phone_kz, "password": make_password,
       "api_key": make_api_key, "otp": make_otp}  # fmt: skip
UNKNOWN_NAMES = ("Сауле", "Галина", "Темирлан", "Камила", "Андрей", "Жансая")


@dataclass(frozen=True)
class Gold:
    start: int
    end: int
    type: str


@dataclass(frozen=True)
class Item:
    subset: str
    lang: str
    text: str
    gold: tuple[Gold, ...]
    known_names: tuple[str, ...] = ()


def _value(ptype: str, rng: random.Random) -> str:
    if ptype == "email":
        return f"{rng.choice(('ali', 'dana', 'user', 'k.ivanova', 'erzhan'))}{rng.randint(1, 999)}@example.{rng.choice(('org', 'com', 'kz'))}"
    return GEN[ptype](rng)


def _wrap(lang: str, ptype: str, value: str, rng: random.Random) -> tuple[str, Gold]:
    carrier_lang = lang if lang != "mixed" else rng.choice(("ru", "kk"))
    prefix_lang = lang if lang != "mixed" else ("kk" if carrier_lang == "ru" else "ru")
    head, _, tail = rng.choice(CARRIERS[carrier_lang]).partition("{v}")
    pre = rng.choice(PREFIX[ptype][prefix_lang])
    start = len(head) + len(pre)
    return f"{head}{pre}{value}{tail}", Gold(start, start + len(value), ptype)


def _spaced(digits: str, rng: random.Random) -> str:
    sep = rng.choice((" ", "-", ".", "  ", " - "))
    g = rng.choice((4, 3, 2))
    return sep.join(digits[i : i + g] for i in range(0, len(digits), g))


_WORDS_RU = ("ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять")
_WORDS_KK = ("нөл", "бір", "екі", "үш", "төрт", "бес", "алты", "жеті", "сегіз", "тоғыз")
_HOMO = {"0": ("O", "О", "o"), "1": ("l", "I")}


def _adversarial_value(ptype: str, rng: random.Random) -> str:
    value = _value(ptype, rng)
    if ptype not in ("card", "iin", "phone", "otp"):
        return value
    digits = "".join(c for c in value if c.isdigit())
    mode = rng.choice(("spaced", "words", "homoglyph"))
    if mode == "words":
        words = rng.choice((_WORDS_RU, _WORDS_KK))
        return ("+" if ptype == "phone" else "") + " ".join(words[int(d)] for d in digits)
    if mode == "homoglyph":
        chars = [rng.choice(_HOMO[c]) if c in _HOMO and rng.random() < 0.3 else c for c in digits]
        return _spaced("".join(chars), rng)
    return ("+" if ptype == "phone" else "") + _spaced(digits, rng)


def _negatives(rng: random.Random, lang: str) -> str:
    return _negatives_from(NEG[lang], rng)


def _negatives_from(templates: tuple[str, ...], rng: random.Random) -> str:
    tpl = rng.choice(templates)
    return tpl.format(y=rng.randint(1990, 2030), n=rng.randint(2, 99), p=rng.randint(100, 99_999),
                      d=f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2020, 2030)}",
                      t=f"{rng.randint(8, 20)}:{rng.choice(('00', '15', '30', '45'))}", r=rng.randint(1, 999),
                      o=rng.randint(10**6, 10**8))  # fmt: skip


def build_corpus(n_per_cell: int = 1500, n_adv: int = 600, n_neg: int = 2000, seed: int = 42) -> list[Item]:
    rng = random.Random(seed)
    items: list[Item] = []
    types = (*GEN, "email")
    for lang in ("ru", "kk", "mixed"):
        for ptype in types:
            for _ in range(n_per_cell):
                text, gold = _wrap(lang, ptype, _value(ptype, rng), rng)
                items.append(Item("positive", lang, text, (gold,)))
    for ptype in ("card", "iin", "phone", "otp"):
        for _ in range(n_adv):
            lang = rng.choice(("ru", "kk"))
            text, gold = _wrap(lang, ptype, _adversarial_value(ptype, rng), rng)
            items.append(Item("adversarial", lang, text, (gold,)))
    for lang in ("ru", "kk"):
        for _ in range(n_neg // 2):
            items.append(Item("negative", lang, _negatives(rng, lang), ()))
    for name in UNKNOWN_NAMES:
        for lang in ("ru", "kk"):
            text, _ = _wrap(lang, "phone", "", rng)
            sentence = f"{name} сказала, что придёт" if lang == "ru" else f"{name} келетінін айтты"
            items.append(Item("person_unknown", lang, sentence, (Gold(0, len(name), "person"),)))
            items.append(Item("person_known", lang, sentence, (Gold(0, len(name), "person"),), known_names=(name,)))
    return items
