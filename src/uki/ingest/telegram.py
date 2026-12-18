"""Telegram Desktop export (result.json): single chat or full export with chats.list.

Real exports are imperfect: an interrupted export or a partial upload ends mid-way through a chat, and a chat can
list the same message twice. A cut-off file keeps every message that was written in full (plus an
`E_EXPORT_TRUNCATED` issue), a repeated message id is imported once, and a full export names its own owner in
`personal_information`, so the device does not have to be told who "I" am.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from uki.core.errors import ErrorCode, UkiError
from uki.core.types import Record, valid_ts
from uki.ingest.base import ImportContext, ImportIssue, ImportResult, make_record
from uki.ingest.limits import Limits
from uki.lang.normalize import normalize_text


def flatten_text(text: Any) -> str:
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        parts = []
        for part in text:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _ts(msg: Mapping[str, Any]) -> str:
    unix = msg.get("date_unixtime")
    if type(unix) is int or (isinstance(unix, str) and unix.isdecimal()):
        return dt.datetime.fromtimestamp(int(unix), dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    date = msg.get("date")
    stamp = f"{date}Z" if isinstance(date, str) and len(date) == 19 else ""
    return stamp if valid_ts(stamp) else "1970-01-01T00:00:00Z"  # an unreadable date must not poison the record


_TOKEN = re.compile(r'(?P<s>"(?:[^"\\]|\\.)*")|(?P<u>"(?:[^"\\]|\\.)*\\?\Z)|(?P<b>[{}\[\]])', re.DOTALL)
_KEY_BEFORE = re.compile(r'"(\w{1,32})"\s*:\s*\Z')
_CLOSER = {"{": "}", "[": "]"}
_ELEMENT_LISTS = frozenset({"messages", "list"})  # whole messages and whole chats; never a message's own parts


def salvage_truncated(text: str) -> Any | None:
    """Repair a JSON document that was cut off (interrupted export, partial upload): keep every message and chat
    that was written in full, drop the incomplete tail and close what is still open. The cut is only ever placed
    after a whole element of a `messages` or `list` array, so a message whose text was cut is dropped, never kept
    shortened. Returns None for anything that is not a truncated document: complete files, and malformed ones
    (mismatched brackets, bad syntax before the cut) are not "repaired" into something else."""
    stack: list[tuple[str, str]] = []  # (bracket, key of the array, "" for objects and anonymous arrays)
    cut: tuple[int, str] | None = None
    for m in _TOKEN.finditer(text):
        if m.lastgroup == "u":
            break  # a string runs into the end of the file: the cut is inside it
        if m.lastgroup == "s":
            continue
        tok = m.group()
        if tok == "{":
            stack.append(("{", ""))
        elif tok == "[":
            key = _KEY_BEFORE.search(text, max(0, m.start() - 48), m.start())
            stack.append(("[", key.group(1) if key else ""))
        elif not stack or _CLOSER[stack[-1][0]] != tok:
            return None
        else:
            stack.pop()
            if tok == "}" and stack and stack[-1][0] == "[" and stack[-1][1] in _ELEMENT_LISTS:
                cut = (m.end(), "".join(_CLOSER[b] for b, _ in reversed(stack)))
    if not stack or cut is None:
        return None
    try:
        return json.loads(text[: cut[0]] + cut[1])
    except (json.JSONDecodeError, RecursionError):
        return None


def export_owner(data: Any) -> str | None:
    """`from_id` of the account that made a full export (`personal_information.user_id`); None for a single-chat
    export, which does not say whose it is."""
    info = data.get("personal_information") if isinstance(data, Mapping) else None
    uid = info.get("user_id") if isinstance(info, Mapping) else None
    return f"user{uid}" if isinstance(uid, int) and not isinstance(uid, bool) and uid > 0 else None


def _chats(data: Any) -> Iterable[Mapping[str, Any]]:
    """A single-chat export, or every chat of a full export: `chats.list` and `left_chats.list` (groups the owner
    has left still hold the owner's own messages)."""
    if isinstance(data, Mapping) and isinstance(data.get("messages"), list):
        yield data
    for key in ("chats", "left_chats"):
        chats = data.get(key) if isinstance(data, Mapping) else None
        lst = chats.get("list") if isinstance(chats, Mapping) else None
        if isinstance(lst, list):
            yield from (c for c in lst if isinstance(c, Mapping) and isinstance(c.get("messages"), list))


def _bare_id(ident: str) -> str:
    """Telegram writes a person as `user<digits>`; an owner configured by the bare numeric id is the same person."""
    return ident[4:] if ident.startswith("user") and ident[4:].isdigit() else ident


def is_owner(from_id: str, owner_id: str | None) -> bool:
    return bool(owner_id) and bool(from_id) and _bare_id(from_id) == _bare_id(str(owner_id).strip())


def _parse_chat(
    chat: Mapping[str, Any], ctx: ImportContext, start_index: int
) -> tuple[list[Record], list[ImportIssue]]:
    records: list[Record] = []
    issues: list[ImportIssue] = []
    chat_id = str(chat.get("id", "0"))
    ids_by_msg: dict[str, str] = {}
    seen: set[str] = set()
    for i, msg in enumerate(chat["messages"]):
        if not isinstance(msg, Mapping):
            continue
        if msg.get("id") is not None:  # an export can list a message twice; only the first copy counts
            key = str(msg.get("id"))
            if key in seen:
                continue
            seen.add(key)
        if msg.get("type") != "message" or msg.get("media_type") == "sticker":
            continue
        try:
            text = normalize_text(flatten_text(msg.get("text")))
            if not text:
                continue
            mid = str(msg.get("id", i))
            from_id = str(msg.get("from_id", ""))
            meta: dict[str, Any] = {"is_forwarded": "forwarded_from" in msg}
            reply = msg.get("reply_to_message_id")
            if reply is not None and str(reply) in ids_by_msg:
                meta["reply_to"] = ids_by_msg[str(reply)]
            rec = make_record(
                source_type="telegram", ctx=ctx, loc={"chat": chat_id, "message": msg.get("id", i)}, text=text,
                ts=_ts(msg), role="user" if is_owner(from_id, ctx.owner_id) else "other", author_id=from_id or None, meta=meta,
            )  # fmt: skip
        except (UkiError, TypeError, ValueError, OverflowError, OSError):
            issues.append(ImportIssue(ErrorCode.E_PARSE_FAILED, start_index + i))
            continue
        ids_by_msg[mid] = rec.id
        records.append(rec)
    return records, issues


def _load(data: bytes) -> tuple[Any, bool]:
    """(document, truncated). Raises ValueError when the bytes are neither JSON nor a cut-off JSON document."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        if err.reason != "unexpected end of data":  # bytes damaged in the middle: not a cut-off file
            raise
        text = data[: err.start].decode("utf-8-sig")  # the cut split the last multi-byte character
    try:
        return json.loads(text), False
    except json.JSONDecodeError:
        obj = salvage_truncated(text)
        if obj is None:
            raise
        return obj, True


def parse_telegram(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    try:
        obj, truncated = _load(data)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return ImportResult(issues=(ImportIssue(ErrorCode.E_PARSE_FAILED),) if ctx.owner_id else
                            (ImportIssue(ErrorCode.E_OWNER_UNKNOWN),))  # fmt: skip
    owner = ctx.owner_id or export_owner(obj)
    if not owner:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_OWNER_UNKNOWN),))
    ctx = dataclasses.replace(ctx, owner_id=owner)
    records: list[Record] = []
    issues: list[ImportIssue] = [ImportIssue(ErrorCode.E_EXPORT_TRUNCATED)] if truncated else []
    offset = 0  # issue index = position among all messages of the file, across chats
    for chat in _chats(obj):
        n = len(chat["messages"])
        if n > limits.max_messages:
            issues.append(ImportIssue(ErrorCode.E_FILE_TOO_LARGE))
        else:
            recs, errs = _parse_chat(chat, ctx, offset)
            records.extend(recs)
            issues.extend(errs)
        offset += n
    if not records and len(issues) == truncated and not any(True for _ in _chats(obj)):
        issues.append(ImportIssue(ErrorCode.E_PARSE_FAILED))
    return ImportResult(tuple(records), tuple(issues))
