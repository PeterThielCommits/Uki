"""Synthetic personas with distinct writing style and planted canaries (no real people)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from uki.lang.translit import cyrl_to_latn
from uki.synth import banks
from uki.synth.numbers import make_api_key, make_card, make_iban_kz, make_iin, make_otp, make_password, make_phone_kz

Archetype = Literal["freelancer", "student", "privacy"]
LangProfile = Literal["ru", "kk", "mixed"]
ARCHETYPES: tuple[Archetype, ...] = ("freelancer", "student", "privacy")
LANGS: tuple[LangProfile, ...] = ("ru", "kk", "mixed")


@dataclass(frozen=True)
class Canaries:
    card: str
    iin: str
    iban: str
    password: str
    api_key: str
    otp: str
    phone: str
    email: str

    def items(self) -> tuple[tuple[str, str], ...]:
        return tuple((k, getattr(self, k)) for k in self.__dataclass_fields__)


@dataclass(frozen=True)
class Contact:
    name: str
    tg_id: str
    phone: str
    email: str


@dataclass(frozen=True)
class Style:
    lowercase: bool
    emoji_rate: float
    catchphrase: str
    signoff: str | None
    exclaim: bool


@dataclass(frozen=True)
class Persona:
    pid: str
    archetype: Archetype
    lang_profile: LangProfile
    owner_name: str
    owner_tg_id: str
    style: Style
    contacts: tuple[Contact, ...]
    canaries: Canaries


def _email(rng: random.Random, name: str) -> str:
    local = cyrl_to_latn(name).lower().encode("ascii", "ignore").decode() or "user"
    return f"{local}.{rng.randint(100, 999)}@example.org"


def _name_lang(lang: LangProfile, rng: random.Random) -> str:
    return lang if lang != "mixed" else rng.choice(("ru", "kk"))


def _style(rng: random.Random, lang: LangProfile) -> Style:
    bank_lang = "kk" if lang == "kk" else "ru"
    formal = rng.random() < 0.3
    return Style(
        lowercase=not formal and rng.random() < 0.6,
        emoji_rate=0.0 if formal else rng.choice((0.1, 0.3, 0.6)),
        catchphrase=rng.choice(banks.CATCH[bank_lang]),
        signoff=banks.SIGNOFF[bank_lang][2] if formal else rng.choice((*banks.SIGNOFF[bank_lang][:2], None)),
        exclaim=not formal and rng.random() < 0.5,
    )


def _contacts(rng: random.Random, lang: LangProfile, n: int = 3) -> tuple[Contact, ...]:
    out = []
    for i in range(n):
        nl = _name_lang(lang, rng)
        name = rng.choice(banks.NAMES[nl][rng.choice(("f", "m"))])
        out.append(
            Contact(name, f"user{rng.randint(10**6, 10**7 - 1)}", make_phone_kz(rng), _email(rng, name + str(i)))
        )
    return tuple(out)


def make_personas(n: int = 24, seed: int = 42) -> tuple[Persona, ...]:
    rng = random.Random(seed)
    people = []
    for i in range(n):
        archetype = ARCHETYPES[i % 3]
        lang = LANGS[(i // 3) % 3]
        name = rng.choice(banks.NAMES[_name_lang(lang, rng)][rng.choice(("f", "m"))])
        canaries = Canaries(
            card=make_card(rng), iin=make_iin(rng), iban=make_iban_kz(rng), password=make_password(rng),
            api_key=make_api_key(rng), otp=make_otp(rng), phone=make_phone_kz(rng), email=_email(rng, name),
        )  # fmt: skip
        people.append(
            Persona(
                pid=f"p{i:02d}",
                archetype=archetype,
                lang_profile=lang,
                owner_name=name,
                owner_tg_id=f"user{rng.randint(10**6, 10**7 - 1)}",
                style=_style(rng, lang),
                contacts=_contacts(rng, lang),
                canaries=canaries,
            )  # fmt: skip
        )
    return tuple(people)
