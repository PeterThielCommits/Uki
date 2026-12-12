"""Style stream: target = the user's own message; interlocutors are context with loss masked.

A long message (a post, a proposal, a plan: Telegram itself splits them at 4096 characters) is cut into pieces at
line, then sentence, then word boundaries. The first piece is trained with the usual conversation context; every
later piece is trained as the continuation of the piece before it. Without this the user's longest, most personal
texts would be dropped whole by the length filter, or silently skipped at training as targets longer than the
model's sequence. A message that is only links carries no style and is not a target (a share link with a project
id must not be memorised either).
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterator, Sequence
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


_SENTENCE_END = re.compile(r"(?<=[.!?…»])\s+")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]{2,}")


def _units(text: str, max_chars: int) -> Iterator[tuple[str, str]]:
    """(unit, joiner before it): lines; a line longer than `max_chars` by sentences; a sentence by words."""
    for line in text.split("\n"):
        joiner = "\n"
        for sent in [line] if len(line) <= max_chars else _SENTENCE_END.split(line):
            while len(sent) > max_chars:
                cut = sent.rfind(" ", 0, max_chars)
                cut = cut if cut > max_chars // 2 else max_chars
                yield sent[:cut].rstrip(), joiner
                sent, joiner = sent[cut:].lstrip(), " "
            if sent.strip():
                yield sent, joiner
            joiner = " "


def split_long(text: str, max_chars: int) -> list[str]:
    """`text` as pieces of at most `max_chars` characters, cut at the most natural boundary available."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    cur, tail = "", ""  # tail: the current piece's last line, when that line opens a list ("Этапы:")
    for unit, joiner in _units(text, max_chars):
        if cur and len(cur) + len(joiner) + len(unit) > max_chars:
            if tail and len(cur) > len(tail) and len(tail) + 1 + len(unit) <= max_chars:
                pieces.append(cur[: len(cur) - len(tail)].rstrip())  # the heading goes with the list it opens
                cur = f"{tail}\n{unit}"
            else:
                pieces.append(cur)
                cur = unit
        else:
            cur = f"{cur}{joiner}{unit}" if cur else unit
        tail = unit if joiner == "\n" and unit.rstrip().endswith(":") else ""
    return [p for p in [*pieces, cur] if p.strip()]


def links_only(text: str) -> bool:
    """True when nothing but links (and punctuation) is left of the message."""
    return bool(_URL.search(text)) and not _WORD.search(_URL.sub(" ", text))


def _context_msg(rec: Record, max_chars: int | None) -> Msg:
    """The owner's earlier turns stay `assistant` (as at inference), loss-masked; interlocutors are `user`.
    A long earlier message contributes only its last piece: what was said right before the reply."""
    text = rec.text if max_chars is None else split_long(rec.text, max_chars)[-1]
    return Msg("assistant" if rec.author.role == "user" else "user", text, False)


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


def style_examples(
    records: Sequence[Record], window: int = 6, max_gap_s: float = 6 * 3600, max_target_chars: int | None = None
) -> list[Example]:
    """`max_target_chars=None` keeps every message whole (the length filter of the build decides)."""
    chats: dict[str, list[Record]] = {}
    for r in records:
        if r.source.type in CHAT_SOURCES:
            chats.setdefault(f"{CHAT_SOURCES[r.source.type]}:{r.source.loc.get('chat', '0')}", []).append(r)
    out: list[Example] = []
    for chat_id, recs in sorted(chats.items()):
        recs = sorted(recs, key=_t)
        session = _sessions(recs, max_gap_s)
        for i, target in enumerate(recs):
            if target.author.role != "user" or target.meta.get("is_forwarded") or links_only(target.text):
                continue
            ctx: list[Record] = []
            prev_t = _t(target)
            for earlier in reversed(recs[max(0, i - window) : i]):
                if prev_t - _t(earlier) > max_gap_s:
                    break
                ctx.append(earlier)
                prev_t = _t(earlier)
            ctx.reverse()
            pieces = [target.text] if max_target_chars is None else split_long(target.text, max_target_chars)
            refs, conv = tuple(c.id for c in ctx) + (target.id,), f"{chat_id}:{session[i]}"
            if ctx:
                msgs = tuple(_context_msg(c, max_target_chars) for c in ctx) + (Msg("assistant", pieces[0], True),)
                out.append(_piece(Example("style", _lang(target), msgs, refs, conversation=conv), pieces[0]))
            for prev, piece in zip(pieces, pieces[1:], strict=False):  # continuation of the message
                msgs = (Msg("assistant", prev, False), Msg("assistant", piece, True))
                out.append(_piece(Example("style", _lang(target), msgs, refs, conversation=conv), piece))
    return out


_OPEN_TAIL = re.compile(r"[:,;(\-–—]\s*\Z")
_CLOSED_TAIL = re.compile(r"[.!?…»\")\]>]\s*\Z")
_LONG = 300


def unfinished(text: str) -> bool:
    """The text stops mid-thought: on a list-opening colon, a comma or a dash, or — for a long text, where a chat
    reply without a full stop is not the norm — without any closing punctuation ("…который позволяет нас"). Training an
    end-of-turn marker there teaches the model to stop mid-sentence."""
    return bool(_OPEN_TAIL.search(text)) or (len(text) > _LONG and not _CLOSED_TAIL.search(text))


def _piece(e: Example, text: str) -> Example:
    """Stopping is taught where a thought ends, not where a piece happens to end. A piece that stops mid-thought
    (on "Этапы:", a list item, a comma, mid-word) is `open_end`: its end-of-turn marker is not trained
    (train/masking). A piece that ends on a finished sentence keeps it, even if the user wrote on: both extremes
    were measured on a real export — training the marker on every piece made answers break off after a colon,
    training it only on a message's last piece made answers run to the token cap and loop."""
    return e.with_quality(open_end=True) if unfinished(text) else e
