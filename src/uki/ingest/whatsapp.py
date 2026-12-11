"""WhatsApp "Export chat" (.txt, without media): Android and iOS layouts, group and private chats.

Android  ``5/26/24, 21:59 - Author: text`` (24 h or ``9:59 PM``; day-first or month-first, ``/`` or ``.``)
iOS      ``[26/05/2024, 21:59:03] Author: text``

The author is whatever the exporting phone shows: a saved contact name or a bare phone number. Only a *hash* of it
reaches the record (``author.id_hash``); the name itself is the caller's business (known-names list for the scrub).
Service lines (joins, renames, encryption notice), media placeholders, deleted messages and the "edited" marker are
not text of the user and never become records.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from dataclasses import dataclass

from uki.core.errors import ErrorCode
from uki.core.types import Record, Role, valid_ts
from uki.ingest.base import ImportContext, ImportIssue, ImportResult, make_record, short_hash
from uki.ingest.limits import Limits
from uki.lang.normalize import normalize_text

_INVISIBLE = dict.fromkeys(
    [0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069, 0xFEFF]
)
_SPACES = str.maketrans({" ": " ", " ": " ", " ": " "})  # iOS puts a narrow NBSP before AM/PM
_HEAD = re.compile(
    r"^\[?(?P<a>\d{1,2})(?P<sep>[/.])(?P<b>\d{1,2})(?P=sep)(?P<y>\d{2}|\d{4}),?\s+"
    r"(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2}))?(?:\s?(?P<ap>[AaPp]\.?[Mm]\.?))?\]?\s*(?:-\s+|(?<=\])\s*)(?P<rest>.*)$"
)
_AUTHOR = re.compile(r"^(?P<who>[^\n:]{1,80}?):\s(?P<text>.*)$", re.DOTALL)
_MEDIA = re.compile(
    r"^(?:<(?:media omitted|без медиафайлов|медиа не включены|медиафайл[^>]*)>"
    r"|(?:image|video|audio|sticker|gif|document|contact card|voice message)\s+omitted"
    r"|<attached:[^>]*>|\S+\.(?:jpg|jpeg|png|webp|opus|mp4|pdf|docx?|xlsx?|vcf)\s*\(file attached\))$",
    re.IGNORECASE,
)
_DELETED = re.compile(
    r"^(?:this message was deleted|you deleted this message|null|waiting for this message.*"
    r"|это сообщение удал[её]но|вы удалили это сообщение|бұл хабарлама жойылды)$",
    re.IGNORECASE,
)
_EDITED = re.compile(r"\s*<(?:this message was edited|это сообщение изменено|хабарлама өзгертілді)>\s*$", re.IGNORECASE)
_URL_ONLY = re.compile(r"^(?:https?://\S+\s*)+$", re.IGNORECASE)
_SNIFF_LINES = 40


@dataclass(frozen=True)
class WaMessage:
    """One parsed chat message; `index` is its position among all messages of the file (service lines excluded)."""

    index: int
    when: dt.datetime
    author: str
    text: str


def _clean_line(line: str) -> str:
    return line.translate(_INVISIBLE).translate(_SPACES)


def looks_like_whatsapp(text: str) -> bool:
    """True when most of the first non-empty lines carry a WhatsApp timestamp header (cheap sniff for `.txt`)."""
    lines = [
        ln for ln in (_clean_line(x) for x in text.split("\n", _SNIFF_LINES * 3)[: _SNIFF_LINES * 3]) if ln.strip()
    ]
    head = lines[:_SNIFF_LINES]
    return len(head) >= 2 and sum(1 for ln in head if _HEAD.match(ln)) >= max(2, len(head) // 2)


def _date_order(pairs: Iterable[tuple[int, int]], sep: str) -> str:
    """'dm' or 'md' from the whole file: a first field > 12 proves day-first, a second field > 12 month-first;
    when nothing proves it, '.' is day-first (Europe/CIS) and '/' month-first (the US/Android default)."""
    first_big = second_big = False
    for a, b in pairs:
        first_big |= a > 12
        second_big |= b > 12
    if first_big and not second_big:
        return "dm"
    if second_big and not first_big:
        return "md"
    return "dm" if sep == "." else "md"


def _when(g: dict[str, str | None], order: str) -> dt.datetime | None:
    a, b = int(g["a"] or 0), int(g["b"] or 0)
    day, month = (a, b) if order == "dm" else (b, a)
    year = int(g["y"] or 0)
    year += 2000 if year < 100 else 0
    hour, minute, sec = int(g["h"] or 0), int(g["m"] or 0), int(g["s"] or 0)
    ap = (g["ap"] or "").lower().replace(".", "")
    if ap:
        hour = hour % 12 + (12 if ap == "pm" else 0)
    try:
        return dt.datetime(year, month, day, hour, minute, sec)
    except ValueError:
        return None


def _split_blocks(text: str) -> list[tuple[dict[str, str | None], str]]:
    """(header groups, body) per entry; continuation lines are glued to the entry above with a newline."""
    blocks: list[tuple[dict[str, str | None], list[str]]] = []
    for raw in text.split("\n"):
        line = _clean_line(raw.rstrip("\r"))
        m = _HEAD.match(line)
        if m:
            blocks.append((m.groupdict(), [m.group("rest")]))
        elif blocks:
            blocks[-1][1].append(line)
    return [(g, "\n".join(body)) for g, body in blocks]


def scan(text: str) -> tuple[list[WaMessage], dict[str, int]]:
    """Text messages in file order plus a census of what was skipped (counts only, never content)."""
    blocks = _split_blocks(text)
    sep = next((g["sep"] or "/" for g, _ in blocks), "/")
    order = _date_order(((int(g["a"] or 0), int(g["b"] or 0)) for g, _ in blocks), sep)
    census = {"entries": len(blocks), "service": 0, "media": 0, "deleted": 0, "empty": 0, "bad_date": 0, "edited": 0}
    out: list[WaMessage] = []
    for g, body in blocks:
        m = _AUTHOR.match(body)
        if not m:  # "X added Y", "Messages are end-to-end encrypted": no "author: " prefix
            census["service"] += 1
            continue
        when = _when(g, order)
        if when is None:
            census["bad_date"] += 1
            continue
        raw = m.group("text")
        census["edited"] += int(bool(_EDITED.search(raw)))
        msg = _EDITED.sub("", raw).strip()
        if not msg:
            census["empty"] += 1
        elif _MEDIA.match(msg):
            census["media"] += 1
        elif _DELETED.match(msg):
            census["deleted"] += 1
        else:
            out.append(WaMessage(len(out), when, m.group("who").strip(), msg))
    census["text"] = len(out)
    return out, census


def iter_messages(text: str) -> list[WaMessage]:
    """All user-authored text messages in file order. Service lines, media, deleted messages: skipped."""
    return scan(text)[0]


def parse_whatsapp(data: str, ctx: ImportContext, limits: Limits | None = None) -> ImportResult:
    """Records for the text messages of one export. `ctx.owner_id` is the owner's *display name as exported*; with
    no owner every record is `unknown` (analysis / corpus mode) and the style stream stays empty: the owner is
    never guessed."""
    lim = limits or Limits()
    msgs = iter_messages(data)
    if not msgs:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_PARSE_FAILED),))
    if len(msgs) > lim.max_messages:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_FILE_TOO_LARGE),))
    chat = short_hash("wa-chat", ctx.source_uri)
    owner = normalize_text(ctx.owner_id) if ctx.owner_id else None
    records: list[Record] = []
    issues: list[ImportIssue] = []
    for m in msgs:
        text = normalize_text(m.text)
        if not text or _URL_ONLY.match(text):
            continue
        ts = m.when.strftime("%Y-%m-%dT%H:%M:%S")
        if not valid_ts(ts):
            issues.append(ImportIssue(ErrorCode.E_PARSE_FAILED, m.index))
            continue
        who = normalize_text(m.author)
        role: Role = "unknown" if owner is None else "user" if who == owner else "other"
        records.append(
            make_record(
                source_type="whatsapp",
                ctx=ctx,
                loc={"chat": chat, "message": m.index},
                text=text,
                ts=ts,
                role=role,
                author_id=who,
                meta={"is_forwarded": False},
            )  # fmt: skip
        )
    return ImportResult(tuple(records), tuple(issues))
