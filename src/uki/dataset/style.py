"""Style stream: target = the user's own message; interlocutors are context with loss masked."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Literal

from uki.core.types import Record
from uki.dataset.types import Example, Msg


def _t(rec: Record) -> float:
    t = dt.datetime.fromisoformat(rec.ts.replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=dt.UTC)).timestamp()  # naive stamps are UTC, not local time


def _lang(rec: Record) -> Literal["ru", "kk", "mixed"]:
    p = rec.lang.primary
    return "kk" if p == "kk" else "mixed" if p == "mixed" else "ru"


def _sessions(recs: Sequence[Record], max_gap_s: float) -> list[int]:
    """Session index per record: a new session starts after a silence longer than max_gap_s."""
    out: list[int] = []
    for i, r in enumerate(recs):
        new = i > 0 and _t(r) - _t(recs[i - 1]) > max_gap_s
        out.append((out[-1] + new) if out else 0)
    return out


def style_examples(records: Sequence[Record], window: int = 6, max_gap_s: float = 6 * 3600) -> list[Example]:
    """Split key = chat + session, so one long chat (the usual single export) still yields many hold-out groups."""
    chats: dict[str, list[Record]] = {}
    for r in records:
        if r.source.type == "telegram":
            chats.setdefault(str(r.source.loc.get("chat", "0")), []).append(r)
    out: list[Example] = []
    for chat_id, recs in sorted(chats.items()):
        recs = sorted(recs, key=_t)
        sessions = _sessions(recs, max_gap_s)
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
            msgs = tuple(Msg("user", c.text, False) for c in ctx) + (Msg("assistant", target.text, True),)
            out.append(
                Example(
                    "style",
                    _lang(target),
                    msgs,
                    tuple(c.id for c in ctx) + (target.id,),
                    conversation=f"tg:{chat_id}:s{sessions[i]}",
                )
            )
    return out
