"""Messenger-chat profile: what a Telegram / WhatsApp import holds before it becomes training data.

Aggregates only (counts, quantiles, histograms), never text or names (I-2): safe to log, show on the device's import
screen, or commit as a lab report. Sessions and style examples use the very rules the dataset builder uses
(`uki.dataset.style`), so "how many examples will this chat give" is answered by the same code that builds them.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from uki.core.types import Record
from uki.dataset.style import CHAT_SOURCES, style_examples

_EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")
_URL = re.compile(r"https?://\S+", re.IGNORECASE)


def _when(rec: Record) -> dt.datetime:
    t = dt.datetime.fromisoformat(rec.ts.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.UTC)


def quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of a non-empty sequence (numpy's default 'linear' method)."""
    if not xs:
        raise ValueError("quantile of an empty sequence")
    if not 0 <= q <= 1:
        raise ValueError("q must be in [0, 1]")
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


@dataclass(frozen=True)
class ChatProfile:
    source: str
    chats: int = 0
    messages: int = 0
    owner_messages: int = 0
    authors: int = 0
    sessions: int = 0
    style_examples: int = 0
    span_days: float = 0.0
    owner_share: float = 0.0
    chars_p50: float = 0.0
    chars_p90: float = 0.0
    owner_chars_p50: float = 0.0
    multiline_share: float = 0.0
    emoji_share: float = 0.0
    url_share: float = 0.0
    reply_latency_s_p50: float | None = None  # owner's answer after another author's message, within one session
    lang: dict[str, int] = field(default_factory=dict)
    script: dict[str, int] = field(default_factory=dict)
    by_hour: tuple[int, ...] = (0,) * 24
    by_weekday: tuple[int, ...] = (0,) * 7  # Monday = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["by_hour"], d["by_weekday"] = list(self.by_hour), list(self.by_weekday)
        return d


def _chat_key(rec: Record) -> str:
    return f"{CHAT_SOURCES[rec.source.type]}:{rec.source.loc.get('chat', '0')}"


def _sessions_and_latency(chats: dict[str, list[Record]], max_gap_s: float) -> tuple[int, list[float]]:
    sessions, latency = 0, []
    for recs in chats.values():
        prev: Record | None = None
        for r in recs:
            gap = None if prev is None else (_when(r) - _when(prev)).total_seconds()
            if gap is None or gap > max_gap_s:
                sessions += 1
            elif r.author.role == "user" and prev is not None and prev.author.role != "user":
                latency.append(gap)
            prev = r
    return sessions, latency


def profile(records: Sequence[Record], source: str = "all", max_gap_s: float = 6 * 3600) -> ChatProfile:
    """Profile of the chat records among `records` (`source`: telegram, whatsapp or all)."""
    chat = [r for r in records if r.source.type in CHAT_SOURCES and source in ("all", r.source.type)]
    if not chat:
        return ChatProfile(source)
    chats: dict[str, list[Record]] = {}
    for r in chat:
        chats.setdefault(_chat_key(r), []).append(r)
    for recs in chats.values():
        recs.sort(key=_when)
    sessions, latency = _sessions_and_latency(chats, max_gap_s)
    owner = [r for r in chat if r.author.role == "user"]
    when = [_when(r) for r in chat]
    lens = [float(len(r.text)) for r in chat]
    n = len(chat)
    hours, days = Counter(t.hour for t in when), Counter(t.weekday() for t in when)
    return ChatProfile(
        source=source,
        chats=len(chats),
        messages=n,
        owner_messages=len(owner),
        authors=len({r.author.id_hash for r in chat if r.author.id_hash}),
        sessions=sessions,
        style_examples=len(style_examples(chat, max_gap_s=max_gap_s)),
        span_days=(max(when) - min(when)).total_seconds() / 86400,
        owner_share=len(owner) / n,
        chars_p50=quantile(lens, 0.5),
        chars_p90=quantile(lens, 0.9),
        owner_chars_p50=quantile([float(len(r.text)) for r in owner], 0.5) if owner else 0.0,
        multiline_share=sum("\n" in r.text for r in chat) / n,
        emoji_share=sum(bool(_EMOJI.search(r.text)) for r in chat) / n,
        url_share=sum(bool(_URL.search(r.text)) for r in chat) / n,
        reply_latency_s_p50=quantile(latency, 0.5) if latency else None,
        lang=dict(sorted(Counter(r.lang.primary for r in chat).items())),
        script=dict(sorted(Counter(r.lang.script for r in chat).items())),
        by_hour=tuple(hours.get(h, 0) for h in range(24)),
        by_weekday=tuple(days.get(d, 0) for d in range(7)),
    )


def profiles(records: Sequence[Record], max_gap_s: float = 6 * 3600) -> dict[str, ChatProfile]:
    """One profile per messenger present, plus `all`."""
    present = sorted({r.source.type for r in records if r.source.type in CHAT_SOURCES})
    out: dict[str, ChatProfile] = {s: profile(records, s, max_gap_s) for s in present}
    out["all"] = profile(records, "all", max_gap_s)
    return out
