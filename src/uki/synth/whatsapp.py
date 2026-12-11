"""Render a synthetic persona's chat (uki.synth.world) as a WhatsApp export, in the formats real phones write.

The same conversation as the Telegram export, so the two importers can be checked against each other: every kept
message must come back with the same text and the same author role. WhatsApp-only noise is added on top (encryption
notice, group events, media placeholders, deleted stubs, the "edited" marker) and must all be dropped or cut.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass
from typing import Any, Literal

from uki.synth.personas import Persona

WaFormat = Literal["android_ru", "android_en_us", "ios_ru", "ios_en_us"]
FORMATS: tuple[WaFormat, ...] = ("android_ru", "android_en_us", "ios_ru", "ios_en_us")
_LRM, _NNBSP = "\u200e", "\u202f"
_NOISE = {  # locale -> (encryption notice, media placeholder, deleted stub, edited marker)
    "ru": ("Сообщения и звонки защищены сквозным шифрованием.", "<Без медиафайлов>", "Данное сообщение удалено",
           "<Это сообщение было изменено>"),
    "en": ("Messages and calls are end-to-end encrypted.", "<Media omitted>", "This message was deleted",
           "<This message was edited>"),
}  # fmt: skip
_IOS_MEDIA = {"ru": "изображение отсутствует", "en": "image omitted"}
P_DELETED, P_EDITED, P_MEDIA = 0.02, 0.03, 0.02


@dataclass(frozen=True)
class Expected:
    """One message the importer must return: the text, whether the owner wrote it, its export timestamp."""

    text: str
    owner: bool
    ts: str


@dataclass(frozen=True)
class WaExport:
    fmt: WaFormat
    text: str
    expected: tuple[Expected, ...]
    noise_lines: int  # system / media / deleted lines that must not become records


def header(t: dt.datetime, fmt: WaFormat) -> str:
    if fmt == "android_ru":
        return f"{t:%d.%m.%Y}, {t.hour}:{t:%M} - "
    if fmt == "android_en_us":
        h12 = t.hour % 12 or 12
        return f"{t.month}/{t.day}/{t:%y}, {h12}:{t:%M}{_NNBSP}{'AM' if t.hour < 12 else 'PM'} - "
    if fmt == "ios_ru":
        return f"[{t:%d.%m.%y}, {t:%H:%M:%S}] "
    h12 = t.hour % 12 or 12
    return f"[{t.month}/{t.day}/{t:%y}, {h12}:{t:%M:%S}{_NNBSP}{'AM' if t.hour < 12 else 'PM'}] "


def _stamp(t: dt.datetime, fmt: WaFormat) -> str:
    """What survives the export: Android writes minutes only, iOS keeps seconds."""
    return (t.replace(second=0) if fmt.startswith("android") else t).strftime("%Y-%m-%dT%H:%M:%S")


def _plain(msg: dict[str, Any]) -> str:
    text = msg.get("text_plain")
    return text if isinstance(text, str) else ""


def display_names(persona: Persona, raw_names: bool = False) -> dict[str, str]:
    """Sender label per Telegram id, as the owner's phone would write it. A contact whose saved name equals the
    owner's or another contact's is shown by phone number (an export cannot tell two equal names apart);
    `raw_names=True` keeps the colliding names, to measure what that ambiguity costs."""
    names = [c.name for c in persona.contacts]
    out = {persona.owner_tg_id: persona.owner_name}
    for c in persona.contacts:
        clash = c.name == persona.owner_name or names.count(c.name) > 1
        out[c.tg_id] = c.phone if clash and not raw_names else c.name
    return out


def render(chat: dict[str, Any], persona: Persona, fmt: WaFormat, seed: int = 42, raw_names: bool = False) -> WaExport:
    """The persona's Telegram chat as one WhatsApp export file. Forwarded posts stay ordinary messages (a WhatsApp
    export does not mark forwards), stickers become media placeholders, service messages become group events."""
    shown = display_names(persona, raw_names)
    rng = random.Random(f"wa:{persona.pid}:{fmt}:{seed}")  # deterministic synthetic data, not crypto
    loc = "ru" if fmt.endswith("_ru") else "en"
    notice, media, deleted, edited = _NOISE[loc]
    ios = fmt.startswith("ios")
    lines: list[str] = []
    expected: list[Expected] = []
    noise = 0
    msgs = chat["messages"]
    first = dt.datetime.strptime(msgs[0]["date"], "%Y-%m-%dT%H:%M:%S")  # noqa: DTZ007 - local wall clock
    group = chat.get("name", "chat")
    if ios:
        lines.append(f"{_LRM}{header(first, fmt)}{group}: {_LRM}{notice}")
    else:
        lines.append(f"{header(first, fmt)}{notice}")
    noise += 1
    for msg in msgs:
        t = dt.datetime.strptime(msg["date"], "%Y-%m-%dT%H:%M:%S")  # noqa: DTZ007
        head = header(t, fmt)
        sender = shown.get(str(msg.get("from_id", "")), str(msg.get("from", "")))
        if msg.get("type") == "service":
            lines.append(
                f"{_LRM}{head}{group}: {_LRM}{sender} pinned a message" if ios else f"{head}{sender} pinned a message"
            )
            noise += 1
            continue
        if msg.get("media_type") == "sticker":
            body = f"{_LRM}{_IOS_MEDIA[loc]}" if ios else media
            lines.append(f"{_LRM if ios else ''}{head}{sender}: {body}")
            noise += 1
            continue
        text = _plain(msg)
        if not text:
            continue
        if rng.random() < P_DELETED:
            lines.append(f"{head}{sender}: {deleted}")
            noise += 1
        if rng.random() < P_MEDIA:
            lines.append(f"{head}{sender}: {media}" if not ios else f"{_LRM}{head}{sender}: {_LRM}{_IOS_MEDIA[loc]}")
            noise += 1
        suffix = f" {edited}" if rng.random() < P_EDITED else ""
        lines.append(f"{head}{sender}: {text}{suffix}")
        expected.append(Expected(text, msg.get("from_id") == persona.owner_tg_id, _stamp(t, fmt)))
    return WaExport(fmt, "\n".join(lines) + "\n", tuple(expected), noise)
