"""Labeled PII corpus typed in Latin: the M3 carriers and prefixes as people type them on a Latin keyboard
(Russian keyboard translit; Kazakh without diacritics, j for ж, q for қ). Separate from `pii_corpus` so the original
corpus and its numbers stay identical. KZ carriers: [Q8: pending native review].
"""

from __future__ import annotations

import random

from uki.synth.pii_corpus import GEN, Gold, Item, _negatives_from, _spaced, _value

CARRIERS = {
    "ru-translit": ("Slushay, vot {v}, tolko nikomu", "Zapishi sebe: {v}", "Kak dogovarivalis — {v}",
                    "{v} — eto na vsyakiy sluchay", "Derzhi {v} i ne teryay", "Napominayu: {v}"),
    "kk-translit": ("Tynda, mine {v}, eshkimge aitpa", "Jazyp al: {v}", "Keliskendei — {v}", "{v} — qajet bolsa",
                    "Al {v}, joghaltpa", "Eske salamyn: {v}"),
}  # fmt: skip
PREFIX = {
    "card": {"ru-translit": ("karta ", "nomer karty ", "kartochka "), "kk-translit": ("karta ", "karta nomiri ", "kartam ")},
    "iin": {"ru-translit": ("IIN ", "iin: ", "moy IIN "), "kk-translit": ("JSN ", "jsn: ", "menin JSN-im ")},
    "iban": {"ru-translit": ("IBAN ", "schet ", "rekvizity "), "kk-translit": ("IBAN ", "shot ", "derekteme ")},
    "phone": {"ru-translit": ("tel. ", "nomer ", "zvoni "), "kk-translit": ("tel. ", "nomir ", "qongyrau shal ")},
    "email": {"ru-translit": ("pochta ", "e-mail ", "pishi "), "kk-translit": ("poshta ", "e-mail ", "jaz ")},
    "password": {"ru-translit": ("parol: ", "parol ", "parol ot vayfaya "),
                 "kk-translit": ("qupia soz: ", "qupia sozi ", "parol: ")},
    "api_key": {"ru-translit": ("klyuch ", "token ", "api "), "kk-translit": ("kilt ", "token ", "api ")},
    "otp": {"ru-translit": ("kod iz sms ", "kod podtverzhdeniya ", "sms-kod "),
            "kk-translit": ("sms kod ", "rastau kody ", "kod ")},
}  # fmt: skip
WORDS = {
    "ru-translit": ("nol", "odin", "dva", "tri", "chetyre", "pyat", "shest", "sem", "vosem", "devyat"),
    "kk-translit": ("nol", "bir", "eki", "ush", "tort", "bes", "alty", "jeti", "segiz", "togyz"),
}  # fmt: skip
NEG = {
    "ru-translit": ("V {y} godu my kupili {n} biletov po {p} tenge.", "Vstrecha {d} v {t}, kabinet {r}.",
                    "Zakaz №{o} dostavyat cherez {n} dney.", "Temperatura byla {n} gradusov, davlenie {r} mm.",
                    "Stranitsa {r}, zadacha {n}, otvet {p}."),
    "kk-translit": ("{y} jyly {n} bilet {p} tengeden satyp aldyq.", "Kezdesu {d} kuni {t}, {r}-kabinet.",
                    "№{o} tapsyrys {n} kunde jetkiziledi.", "{r}-bet, {n}-esep, jauaby {p}."),
}  # fmt: skip
LANGS = tuple(CARRIERS)
TYPES = (*GEN, "email")


def _wrap(lang: str, ptype: str, value: str, rng: random.Random) -> tuple[str, Gold]:
    head, _, tail = rng.choice(CARRIERS[lang]).partition("{v}")
    pre = rng.choice(PREFIX[ptype][lang])
    start = len(head) + len(pre)
    return f"{head}{pre}{value}{tail}", Gold(start, start + len(value), ptype)


def _adversarial(lang: str, ptype: str, rng: random.Random) -> str:
    digits = "".join(c for c in _value(ptype, rng) if c.isdigit())
    if rng.random() < 0.5:
        return ("+" if ptype == "phone" else "") + _spaced(digits, rng)
    return " ".join(WORDS[lang][int(d)] for d in digits)  # dictated in words, typed in Latin


def build_translit_corpus(n_per_cell: int = 600, n_adv: int = 600, n_neg: int = 2000, seed: int = 42) -> list[Item]:
    rng = random.Random(seed)
    items: list[Item] = []
    for lang in LANGS:
        for ptype in TYPES:
            for _ in range(n_per_cell):
                text, gold = _wrap(lang, ptype, _value(ptype, rng), rng)
                items.append(Item("positive", lang, text, (gold,)))
        for ptype in ("card", "iin", "phone", "otp"):
            for _ in range(n_adv // 2):
                text, gold = _wrap(lang, ptype, _adversarial(lang, ptype, rng), rng)
                items.append(Item("adversarial", lang, text, (gold,)))
        for _ in range(n_neg // 2):
            items.append(Item("negative", lang, _negatives_from(NEG[lang], rng), ()))
    return items
