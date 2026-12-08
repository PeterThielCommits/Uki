"""Build a persona's synthetic 'phone': Telegram group export + study notes + PII ground truth."""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from typing import Any

from uki.synth import banks
from uki.synth.personas import Persona, Style

PII_TYPES = ("card", "iin", "iban", "password", "api_key", "otp", "phone", "email")
P_PII_USER = 0.04
P_PII_OTHER = 0.04


@dataclass(frozen=True)
class PiiLabel:
    message_id: int
    start: int
    end: int
    type: str
    owner: str  # "own" | "other"
    value: str


@dataclass(frozen=True)
class Note:
    name: str
    lang: str
    text: str


@dataclass(frozen=True)
class World:
    persona_id: str
    telegram: dict[str, Any]
    notes: tuple[Note, ...]
    pii_labels: tuple[PiiLabel, ...]


def _msg_lang(p: Persona, rng: random.Random) -> str:
    if p.lang_profile == "mixed":
        return rng.choice(("ru", "kk"))
    if p.lang_profile == "kk":
        return "kk" if rng.random() < 0.9 else "ru"
    return "ru"


def _fill(tpl: str, rng: random.Random, lang: str, archetype: str, name: str) -> str:
    return tpl.format(topic=rng.choice(banks.TOPICS[archetype][lang]), time=rng.choice(banks.TIMES[lang]), name=name)


def apply_style(text: str, style: Style, rng: random.Random) -> str:
    out = text
    if rng.random() < 0.5:
        out = f"{style.catchphrase}, {out}"
    out = out.lower() if style.lowercase else out[:1].upper() + out[1:]
    if style.exclaim and rng.random() < 0.5:
        out = out.rstrip(".!?") + "!!"
    if rng.random() < style.emoji_rate:
        out = f"{out} {rng.choice(banks.EMOJI)}"
    if style.signoff and rng.random() < 0.3:
        out = f"{out}\n{style.signoff}"
    return out


def _with_pii(text: str, rng: random.Random, lang: str, ptype: str, value: str) -> tuple[str, int, int]:
    tpl = rng.choice(banks.PII_TEMPLATES[ptype][lang])
    prefix, _, suffix = tpl.partition("{v}")
    carrier = f"{text}. {prefix}"
    start = len(carrier)
    return f"{carrier}{value}{suffix}", start, start + len(value)


def _as_tg_text(text: str, start: int | None, end: int | None, ptype: str | None, rng: random.Random) -> Any:
    if start is None or end is None or ptype not in ("phone", "email") or rng.random() < 0.5:
        return text
    kind = "phone" if ptype == "phone" else "email"
    return [text[:start], {"type": kind, "text": text[start:end]}, text[end:]]


def _notes(p: Persona, rng: random.Random) -> tuple[Note, ...]:
    langs = ("ru", "kk") if p.lang_profile == "mixed" else (p.lang_profile,)
    notes = []
    for lang in langs:
        for title, facts in banks.NOTES[lang]:
            if p.archetype != "student" and rng.random() < 0.5:
                continue
            lines = [f"# {title}", ""] + [f"- **{term}** — {definition}." for term, definition in facts]
            notes.append(Note(name=f"{title}.md", lang=lang, text="\n".join(lines) + "\n"))
    return tuple(notes)


def build_world(p: Persona, seed: int = 42, n_messages: int = 400) -> World:  # noqa: PLR0915
    rng = random.Random(f"{p.pid}:{seed}")
    t = dt.datetime(2026, 1, 5, 9, 0, tzinfo=dt.UTC)
    messages: list[dict[str, Any]] = []
    labels: list[PiiLabel] = []
    for mid in range(1, n_messages + 1):
        t += dt.timedelta(minutes=rng.choice((1, 2, 5, 15, 60, 600)))
        base = {"id": mid, "date": t.strftime("%Y-%m-%dT%H:%M:%S"), "date_unixtime": str(int(t.timestamp()))}
        roll = rng.random()
        if roll < 0.02:
            messages.append({**base, "type": "service", "actor": p.owner_name, "action": "pin_message"})
            continue
        lang = _msg_lang(p, rng)
        if roll < 0.04:
            fwd = {"from": p.owner_name, "from_id": p.owner_tg_id, "forwarded_from": "Канал ЖКХ"}
            messages.append(
                {**base, "type": "message", **fwd, "text": banks.FORWARDED[lang], "text_plain": banks.FORWARDED[lang]}
            )
            continue
        if roll < 0.05:
            c = rng.choice(p.contacts)
            messages.append(
                {**base, "type": "message", "from": c.name, "from_id": c.tg_id, "media_type": "sticker", "text": ""}
            )
            continue
        is_user = rng.random() < 0.5
        contact = rng.choice(p.contacts)
        start = end = None
        ptype: str | None = None
        if is_user:
            text = apply_style(
                _fill(rng.choice(banks.USER_MSG[lang]), rng, lang, p.archetype, contact.name), p.style, rng
            )
            if rng.random() < P_PII_USER:
                ptype = rng.choice(PII_TYPES)
                text, start, end = _with_pii(text, rng, lang, ptype, getattr(p.canaries, ptype))
                labels.append(PiiLabel(mid, start, end, ptype, "own", text[start:end]))
            sender = {"from": p.owner_name, "from_id": p.owner_tg_id}
        else:
            text = _fill(rng.choice(banks.OTHER_MSG[lang]), rng, lang, p.archetype, p.owner_name)
            if rng.random() < P_PII_OTHER:
                ptype = rng.choice(("phone", "email"))
                text, start, end = _with_pii(text, rng, lang, ptype, getattr(contact, ptype))
                labels.append(PiiLabel(mid, start, end, ptype, "other", text[start:end]))
            sender = {"from": contact.name, "from_id": contact.tg_id}
        tg_text = _as_tg_text(text, start, end, ptype, rng)
        messages.append({**base, "type": "message", **sender, "text": tg_text, "text_plain": text})
    chat = {"name": f"Работа {p.pid}", "type": "private_group", "id": 4242, "messages": messages}
    return World(persona_id=p.pid, telegram=chat, notes=_notes(p, rng), pii_labels=tuple(labels))
