"""Telegram Desktop export (result.json): single chat or full export with chats.list."""

from __future__ import annotations

import datetime as dt
import json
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
    if isinstance(unix, str) and unix.isdigit():
        return dt.datetime.fromtimestamp(int(unix), dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    date = msg.get("date")
    stamp = f"{date}Z" if isinstance(date, str) and len(date) == 19 else ""
    return stamp if valid_ts(stamp) else "1970-01-01T00:00:00Z"  # an unreadable date must not poison the record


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
    for i, msg in enumerate(chat["messages"]):
        if not isinstance(msg, Mapping) or msg.get("type") != "message" or msg.get("media_type") == "sticker":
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
        except (UkiError, TypeError, ValueError, OverflowError):
            issues.append(ImportIssue(ErrorCode.E_PARSE_FAILED, start_index + i))
            continue
        ids_by_msg[mid] = rec.id
        records.append(rec)
    return records, issues


def parse_telegram(data: bytes, ctx: ImportContext, limits: Limits) -> ImportResult:
    if not ctx.owner_id:
        return ImportResult(issues=(ImportIssue(ErrorCode.E_OWNER_UNKNOWN),))
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return ImportResult(issues=(ImportIssue(ErrorCode.E_PARSE_FAILED),))
    records: list[Record] = []
    issues: list[ImportIssue] = []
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
    if not records and not issues and not any(True for _ in _chats(obj)):
        issues.append(ImportIssue(ErrorCode.E_PARSE_FAILED))
    return ImportResult(tuple(records), tuple(issues))
