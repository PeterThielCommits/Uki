"""Style stream: target = the user's own message; interlocutors are context with loss masked."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Literal

from uki.core.types import Record
from uki.dataset.types import Example, Msg

# messenger exports that hold conversations -> prefix of their conversation key (the split groups by it)
CHAT_SOURCES = {"telegram": "tg", "whatsapp": "wa"}


def _t(rec: Record) -> float:
    t = dt.datetime.fromisoformat(rec.ts.replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=dt.UTC)).timestamp()  # naive stamps are UTC, not local time


def _lang(rec: Record) -> Literal["ru", "kk", "mixed"]:
    p = rec.lang.primary
    return "kk" if p == "kk" else "mixed" if p == "mixed" else "ru"


def _context_msg(rec: Record) -> Msg:
    """The owner's earlier turns stay `assistant` (as at inference), loss-masked; interlocutors are `user`."""
    return Msg("assistant" if rec.author.role == "user" else "user", rec.text, False)


def _sessions(recs: Sequence[Record], max_gap_s: float) -> list[str]:
    """Session key per message: a new session starts after a gap > max_gap_s (same rule that cuts the context
    window), so examples of different sessions never share a context record. The key is the id of the session's
    FIRST message, not a running counter: importing older history later must not renumber (and so re-split) the
    sessions that were already assigned to train or hold-out."""
    out: list[str] = []
    first = ""
    for i, r in enumerate(recs):
        if i == 0 or _t(r) - _t(recs[i - 1]) > max_gap_s:
            first = r.id
        out.append(first)
    return out


def style_examples(records: Sequence[Record], window: int = 6, max_gap_s: float = 6 * 3600) -> list[Example]:
    chats: dict[str, list[Record]] = {}
    for r in records:
        if r.source.type in CHAT_SOURCES:
            chats.setdefault(f"{CHAT_SOURCES[r.source.type]}:{r.source.loc.get('chat', '0')}", []).append(r)
    out: list[Example] = []
    for chat_id, recs in sorted(chats.items()):
        recs = sorted(recs, key=_t)
        session = _sessions(recs, max_gap_s)
        for i, target in enumerate(recs):
            if target.author.role != "user" or target.meta.get("is_forwarded"):
                continue
            ctx: list[Record] = []
            prev_t = _t(target)
            for earlier in reversed(recs[max(0, i - window) : i]):
                if prev_t - _t(earlier) > max_gap_s:
                    break
                ctx.append(earlier)
                prev_t = _t(earlier)
            if not ctx:
                continue
            ctx.reverse()
            msgs = tuple(_context_msg(c) for c in ctx) + (Msg("assistant", target.text, True),)
            out.append(
                Example(
                    "style", _lang(target), msgs, tuple(c.id for c in ctx) + (target.id,), conversation=f"{chat_id}:{session[i]}"
                )
            )
    return out
