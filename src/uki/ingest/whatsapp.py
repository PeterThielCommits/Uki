"""WhatsApp chat export: the `.txt` of "Export chat" (Android and iOS, any locale) or the `.zip` it ships in.

A WhatsApp export carries no ids, no time zone and no reply links, only lines like

    Android  31.12.2025, 21:15 - Айгерим: текст            12/31/25, 9:15 PM - Aigerim: text
    iOS      [31.12.25, 21:15:07] Айгерим: текст            [12/31/25, 9:15:07 PM] Aigerim: text

with continuation lines for multi-line messages. The date order (day-first or month-first) is a property of the
phone's locale, not of the file, so it is resolved once per file from the dates themselves (`_date_order`).

Dropped, never trained on: system lines (no `sender: ` part, or an iOS body that starts with U+200E, the mark iOS
puts before system and attachment texts), media placeholders (`<Media omitted>`, `<Без медиафайлов>`, `<attached:
…>`: a whole body in angle brackets), deleted-message stubs and view-once `null` bodies. The "edited" marker is cut
from the end of a kept message.

The owner is named explicitly (`ImportContext.owner_id` / `owner_names`: the display name or phone number the export
shows for the owner); nothing is guessed. Timestamps are the phone's local wall-clock time, stored without an offset.
"""

from __future__ import annotations

import datetime as dt
import io
import re
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Literal

from uki.core.errors import ErrorCode, UkiError
from uki.core.types import Record
from uki.ingest.archive import check_member, safe_members
from uki.ingest.base import ImportContext, ImportIssue, ImportResult, make_record, short_hash
from uki.ingest.limits import Deadline, Limits
from uki.ingest.text import decode
from uki.lang.normalize import normalize_text

DateOrder = Literal["dmy", "mdy", "ymd"]

_BIDI = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_DATE = r"(?P<d1>\d{1,4})[./-](?P<d2>\d{1,2})[./-](?P<d3>\d{1,4})"
_TIME = r"(?P<hh>\d{1,2})[:.](?P<mm>\d{2})(?:[:.](?P<ss>\d{2}))?"
_AMPM = r"(?:[\s\u202f\u00a0]?(?P<ampm>[AaPp]\.?\s?[Mm]\.?))?"
_SP = r"[\s\u202f\u00a0]"
_HEADER = re.compile(  # iOS `[date, time] body`; Android `date, time - body`
    rf"^(?P<open>\[)?{_DATE},?{_SP}+{_TIME}{_AMPM}(?(open)\]{_SP}+|{_SP}+[-\u2013\u2014]{_SP}+)(?P<body>.*)$"
)
_SENDER = re.compile(r"^(?P<sender>[^:\n]{1,80}?): (?P<text>.*)$", re.DOTALL)
_PLACEHOLDER = re.compile(r"^<[^<>\n]{1,80}>$")  # <Media omitted>, <Без медиафайлов>, <attached: 0001-PHOTO.jpg>
# exact bodies WhatsApp writes instead of a message (en / ru / kk); compared case-insensitively after normalization
_STUBS = frozenset(
    s.casefold()
    for s in (
        "null", "This message was deleted", "You deleted this message", "This message was deleted.",
        "Данное сообщение удалено", "Вы удалили данное сообщение", "Это сообщение удалено", "Сообщение удалено",
        "Бұл хабар жойылды", "Сіз бұл хабарды жойдыңыз", "Missed voice call", "Missed video call",
        "Пропущенный аудиозвонок", "Пропущенный видеозвонок", "Waiting for this message. This may take a while.",
        "Ожидание сообщения. Это может занять некоторое время.",
    )
)  # fmt: skip
_EDITED = re.compile(
    r"\s*<(?:This message was edited|Это сообщение было изменено|Сообщение изменено|Бұл хабар өзгертілді)>$",
    re.IGNORECASE,
)
_OMITTED = ("omitted", "отсутствует")  # iOS: "image omitted", "изображение отсутствует"
_QUOTES = frozenset('"«»“”„')
_PHONE_CHARS = re.compile(r"^[+\d\s()\-.]{7,}$")
_DEADLINE_EVERY = 2048  # lines between wall-clock checks


@dataclass(frozen=True)
class WaMessage:
    """One parsed export message before it becomes a Record. `system` = no sender (group events, encryption note)."""

    index: int  # ordinal among header lines of the file
    date: tuple[int, int, int]  # raw numeric fields as written, resolved by the file's date order
    time: tuple[int, int, int]  # 24-hour clock
    sender: str
    body: str
    system: bool
    twelve_hour: bool = False
    quoted: bool = False  # sender part holds a quote: an event ('changed the subject to "a: b"') or a quoted name


@dataclass(frozen=True)
class WaStats:
    """Counts of what the parser saw and dropped: numbers only (I-2)."""

    headers: int = 0
    system: int = 0
    media: int = 0
    deleted: int = 0
    empty: int = 0
    edited: int = 0
    date_order: str = ""


def _clean_line(line: str) -> str:
    return line.lstrip("\ufeff")


def _hour24(hh: int, ampm: str | None) -> int:
    if not ampm:
        return hh
    if not 1 <= hh <= 12:
        return 24  # _stamp rejects the invalid hour instead of wrapping it modulo 12
    pm = ampm.strip().lower().startswith("p")
    return (hh % 12) + (12 if pm else 0)


def _iter_messages(text: str, limits: Limits) -> Iterator[WaMessage]:
    """Header lines start a message; any other line continues the current one (multi-line messages)."""
    deadline = Deadline(limits.max_seconds)
    head: re.Match[str] | None = None
    lines: list[str] = []
    index = 0
    for n, raw in enumerate(text.split("\n")):
        if n % _DEADLINE_EVERY == 0:
            deadline.check()
        line = _clean_line(raw.rstrip("\r"))
        m = _HEADER.match(line.lstrip("\u200e\u200f"))  # iOS may mark the line itself; the body keeps its own mark
        if m is None:
            if head is not None:
                lines.append(line)
            continue
        if head is not None:
            yield _message(head, index - 1, lines)
        head, lines = m, [m.group("body")]
        index += 1
    if head is not None:
        yield _message(head, index - 1, lines)


def _message(m: re.Match[str], index: int, lines: list[str]) -> WaMessage:
    body = "\n".join(lines)
    date = (int(m.group("d1")), int(m.group("d2")), int(m.group("d3")))
    twelve = m.group("ampm") is not None
    time = (_hour24(int(m.group("hh")), m.group("ampm")), int(m.group("mm")), int(m.group("ss") or 0))
    sm = _SENDER.match(body)
    if sm is None:
        return WaMessage(index, date, time, "", body, system=True, twelve_hour=twelve)
    if _QUOTES & set(sm.group("sender")):  # 'X changed the subject to "a: b"' is an event... or a name like 'Ай "Ая"'
        return WaMessage(index, date, time, sm.group("sender"), sm.group("text"), system=True, twelve_hour=twelve,
                         quoted=True)  # fmt: skip
    return WaMessage(index, date, time, sm.group("sender"), sm.group("text"), system=False, twelve_hour=twelve)


def _year(y: int) -> int:
    return 2000 + y if y < 100 else y


def _resolve(date: tuple[int, int, int], order: DateOrder) -> tuple[int, int, int]:
    a, b, c = date
    if order == "ymd":
        return _year(a), b, c
    if order == "mdy":
        return _year(c), a, b
    return _year(c), b, a


def _stamp(msg: WaMessage, order: DateOrder) -> dt.datetime | None:
    y, mo, d = _resolve(msg.date, order)
    try:
        return dt.datetime(y, mo, d, *msg.time)  # noqa: DTZ001 - export time is the phone's local wall clock
    except ValueError:
        return None


def _backward_steps(msgs: Sequence[WaMessage], order: DateOrder) -> int:
    """How many consecutive messages would go back in time (or be impossible dates) under `order`."""
    bad, prev = 0, None
    for msg in msgs:
        t = _stamp(msg, order)
        if t is None:
            bad += 1
            continue
        if prev is not None and t < prev:
            bad += 1
        prev = t
    return bad


def date_order(msgs: Sequence[WaMessage], twelve_hour: bool) -> DateOrder:
    """Day-first or month-first for the whole file: a field > 12 decides; else the order whose timeline runs
    forward; a tie (every date has day <= 12) goes to month-first only for 12-hour US-style exports."""
    votes: Counter[DateOrder] = Counter()
    for msg in msgs:
        a, b, _ = msg.date
        if a >= 1000 and _stamp(msg, "ymd"):
            votes["ymd"] += 1
        elif 12 < a <= 31 and _stamp(msg, "dmy"):
            votes["dmy"] += 1
        elif 12 < b <= 31 and _stamp(msg, "mdy"):
            votes["mdy"] += 1
    if votes:
        return votes.most_common(1)[0][0]
    dmy, mdy = _backward_steps(msgs, "dmy"), _backward_steps(msgs, "mdy")
    if dmy != mdy:
        return "dmy" if dmy < mdy else "mdy"
    return "mdy" if twelve_hour else "dmy"


def _norm_name(name: str) -> str:
    return unicodedata.normalize("NFC", " ".join(_BIDI.sub("", name).split())).casefold()


def _digits(s: str) -> str:
    return "".join(ch for ch in s if ch.isdigit())


def owner_matcher(ctx: ImportContext) -> set[str]:
    """Normalized identities of the owner: owner_id and owner_names; phone numbers also by their digits."""
    out: set[str] = set()
    for ident in (ctx.owner_id, *ctx.owner_names):
        if ident and ident.strip():
            out.add(_norm_name(ident))
            if _PHONE_CHARS.fullmatch(ident.strip()) and len(_digits(ident)) >= 7:
                out.add("tel:" + _digits(ident))
    return out


def _is_owner(sender: str, owner: set[str]) -> bool:
    if _norm_name(sender) in owner:
        return True
    return bool(_PHONE_CHARS.fullmatch(sender.strip())) and ("tel:" + _digits(sender)) in owner


def looks_like_whatsapp(text: str) -> bool:
    """The first non-empty line is a WhatsApp header and at least two header lines exist (sniffed, never by name:
    the device stores imports under a content hash)."""
    headers = 0
    first = True
    for raw in text.split("\n", 400)[:400]:
        line = _BIDI.sub("", _clean_line(raw)).strip()
        if not line:
            continue
        hit = _HEADER.match(line) is not None
        if first and not hit:
            return False
        first = False
        headers += hit
        if headers >= 2:
            return True
    return False


def _classify(body: str) -> tuple[str, str]:
    """(kind, text): kind is 'ok', 'media', 'deleted', 'empty' or 'system_ios'."""
    if body.startswith("\u200e"):  # iOS marks its own texts: attachments ("image omitted") and group events
        rest = normalize_text(_BIDI.sub("", body)).casefold()
        return ("media" if _PLACEHOLDER.fullmatch(rest) or rest.endswith(_OMITTED) else "system_ios"), ""
    text = normalize_text(_BIDI.sub("", body))
    if not text:
        return "empty", ""
    if _PLACEHOLDER.fullmatch(text):
        return "media", ""
    if text.casefold() in _STUBS:
        return "deleted", ""
    return "ok", text


def _quoted_senders(msgs: list[WaMessage], owner: set[str]) -> list[WaMessage]:
    """A sender part with a quote is a participant, not an event, when it is the owner or writes more than once:
    an event's "sender" carries its own changing text ('X changed the subject to "a'), a quoted display name repeats."""
    seen = Counter(_norm_name(m.sender) for m in msgs if m.quoted)
    return [replace(m, system=False, quoted=False)
            if m.quoted and (_is_owner(m.sender, owner) or seen[_norm_name(m.sender)] >= 2) else m
            for m in msgs]  # fmt: skip


def parse_whatsapp_text(text: str, ctx: ImportContext, limits: Limits) -> tuple[ImportResult, WaStats]:
    owner = owner_matcher(ctx)
    if not owner:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_OWNER_UNKNOWN),)), WaStats()
    if len(text) > limits.max_chars:
        raise UkiError(ErrorCode.E_BUDGET_EXCEEDED, {"chars": len(text)})
    msgs = list(_iter_messages(text, limits))
    if len(msgs) > limits.max_messages:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_FILE_TOO_LARGE),)), WaStats(headers=len(msgs))
    if not msgs:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_PARSE_FAILED),)), WaStats()
    msgs = _quoted_senders(msgs, owner)
    order = date_order(msgs, twelve_hour=any(m.twelve_hour for m in msgs))
    senders = sorted({_norm_name(m.sender) for m in msgs if not m.system})
    chat = short_hash("wa-chat", *senders)
    counts = {"system": 0, "media": 0, "deleted": 0, "empty": 0, "edited": 0}
    records: list[Record] = []
    issues: list[ImportIssue] = []
    owner_seen = False
    for msg in msgs:
        if msg.system:
            counts["system"] += 1
            continue
        kind, body = _classify(msg.body)
        if kind != "ok":
            counts["system" if kind == "system_ios" else kind] += 1
            continue
        stripped = _EDITED.sub("", body)
        if stripped != body:  # never empty: a body that is only the marker is a placeholder, dropped above
            counts["edited"] += 1
            body = stripped
        stamp = _stamp(msg, order)
        if stamp is None:
            issues.append(ImportIssue(ErrorCode.E_PARSE_FAILED, msg.index))
            continue
        is_owner = _is_owner(msg.sender, owner)
        owner_seen = owner_seen or is_owner
        try:
            records.append(
                make_record(
                    source_type="whatsapp", ctx=ctx, loc={"chat": chat, "message": msg.index}, text=body,
                    ts=stamp.strftime("%Y-%m-%dT%H:%M:%S"), role="user" if is_owner else "other",
                    author_id=_norm_name(msg.sender),
                )
            )  # fmt: skip
        except UkiError:
            issues.append(ImportIssue(ErrorCode.E_PARSE_FAILED, msg.index))
    if records and not owner_seen:
        issues.append(ImportIssue(ErrorCode.E_OWNER_UNKNOWN))  # the named owner never wrote here: say so, don't guess
    stats = WaStats(headers=len(msgs), date_order=order, **counts)
    return ImportResult(tuple(records), tuple(issues)), stats


def parse_whatsapp(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    return parse_whatsapp_text(decode(data), ctx, limits)[0]


def _chat_member(names: Sequence[str], peek: dict[str, bytes]) -> str | None:
    """The chat text inside an export zip: iOS `_chat.txt`, Android `WhatsApp Chat with ….txt`, else the only `.txt`
    whose content looks like an export."""
    txt = [n for n in names if PurePosixPath(n).suffix.lower() == ".txt"]
    for n in txt:
        if PurePosixPath(n).name == "_chat.txt":
            return n
    looks = [n for n in txt if looks_like_whatsapp(decode(peek[n]))]
    return looks[0] if len(looks) == 1 else None


def parse_whatsapp_zip(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    """Only the chat text is read; media files in the archive are never opened."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, ValueError):
        return ImportResult(issues=(ImportIssue(ErrorCode.E_PARSE_FAILED),))
    with zf:
        infos = safe_members(zf, limits)
        texts = {i.filename: i for i in infos if PurePosixPath(i.filename).suffix.lower() == ".txt"}
        peek = {n: _read_member(zf, i, limits, 4096) for n, i in texts.items()}
        name = _chat_member(sorted(texts), peek)
        if name is None:
            return ImportResult(issues=(ImportIssue(ErrorCode.E_UNSUPPORTED),))
        blob = _read_member(zf, texts[name], limits, limits.max_zip_uncompressed)
    return parse_whatsapp(blob, ctx, limits)


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limits: Limits, cap: int) -> bytes:
    """At most `cap` bytes of one member, after its declared size and ratio pass `check_member`. zipfile never inflates
    past the declared size, and a member whose data disagrees with its header fails its CRC (-> E_PARSE_FAILED)."""
    check_member(info, limits)
    with zf.open(info) as fh:
        return fh.read(min(cap, info.file_size))
