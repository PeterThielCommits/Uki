"""Logging that cannot carry user text (I-2).

`install()` wraps the LogRecord factory and `Logger.makeRecord`, so *every* logger in the process (uki.*,
children, third-party libraries such as pypdf) is covered, not one named logger:
  * arguments are always replaced by `<str:len=N,h=xxxxxxxx>`; small numbers pass through, numbers of 7+ digits
    (IIN, card, phone) are redacted like text;
  * `h` is an HMAC under a per-process random key: equal values match within one run, but a short digest of a
    low-entropy value (OTP, phone) cannot be brute-forced back from the log;
  * a message template is trusted only if it equals a string constant of the calling code object, which
    f-strings and concatenations never do; any other message is replaced wholesale;
  * `extra=` fields (any non-standard record attribute) are redacted like arguments;
  * exception text, tracebacks and stack info are dropped, only the exception type name is kept.
`ScrubFilter` re-checks a record on every call: a record whose msg/args changed after scrubbing (a later
filter, `logging.makeLogRecord`) is scrubbed again with no trusted template.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import sys
from collections.abc import Callable
from types import FrameType
from typing import Any

_NON_ASCII = re.compile(r"[^\x00-\x7f]")
_SPEC = re.compile(r"%%|%[-#0 +]*\d*(?:\.\d+)?[diouxXeEfFgGcrsa]")
_REDACTED = re.compile(r"<\w+:len=\d+,h=[0-9a-f]{8}>")
_KEY = os.urandom(32)  # per process: digests are comparable within a run only
_MAX_PLAIN = 10**6  # numbers with 7+ digits may be an IIN, a card or a phone
_ORIG_FACTORY: Callable[..., logging.LogRecord] | None = None
_SKIP_FILES = {logging.__file__, __file__}
_STANDARD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message", "asctime", "taskName", "_uki_scrubbed",
}  # fmt: skip


def _redact(value: str, kind: str = "str") -> str:
    digest = hmac.new(_KEY, value.encode("utf-8", errors="surrogatepass"), hashlib.sha256).hexdigest()[:8]
    return f"<{kind}:len={len(value)},h={digest}>"


def _safe_arg(arg: Any) -> Any:
    if isinstance(arg, bool):
        return arg
    if isinstance(arg, (int, float)):
        return arg if abs(arg) < _MAX_PLAIN else _redact(str(arg), "num")
    return _redact(str(arg))


def _as_str_specs(template: str) -> str:
    """`%d` / `%.2f` -> `%s`, for a redacted number in a numeric slot; `%%` stays."""
    return _SPEC.sub(lambda m: m.group(0) if m.group(0) == "%%" else "%s", template)


def scrub_message(msg: str, args: tuple[Any, ...]) -> str:
    """Pure helper: redact args; redact a template that carries non-ASCII text."""
    template = msg if not _NON_ASCII.search(msg) else _redact(msg)
    safe = tuple(_safe_arg(a) for a in args)
    if not safe:
        return template
    for candidate in (template, _as_str_specs(template)):
        try:
            return candidate % safe
        except (TypeError, ValueError):
            continue
    return _redact(template)


def _caller_constants() -> frozenset[str]:
    frame: FrameType | None = sys._getframe(2)  # noqa: SLF001 - skip _factory and LogRecord machinery
    while frame is not None and frame.f_code.co_filename in _SKIP_FILES:
        frame = frame.f_back
    if frame is None:
        return frozenset()
    return frozenset(c for c in frame.f_code.co_consts if isinstance(c, str))


def _scrub_extras(record: logging.LogRecord) -> None:
    for key, value in list(record.__dict__.items()):
        if key in _STANDARD_ATTRS or (isinstance(value, str) and _REDACTED.fullmatch(value)):
            continue
        setattr(record, key, _safe_arg(value))


def _scrub_record(record: logging.LogRecord, trusted: frozenset[str]) -> None:
    if getattr(record, "_uki_scrubbed", None) == (record.msg, record.args):
        # A later filter may attach diagnostics without touching the message.
        record.exc_info = record.exc_text = record.stack_info = None
        return
    msg = record.msg if isinstance(record.msg, str) else _redact(str(record.msg), "obj")
    args: tuple[Any, ...]
    if msg in trusted:
        args = record.args if isinstance(record.args, tuple) else ((record.args,) if record.args else ())
    else:
        msg, args = _redact(msg, "msg"), ()
    record.msg = scrub_message(msg, args)
    record.args = ()
    if record.exc_info and record.exc_info[0] is not None:
        record.msg = f"{record.msg} [exc={record.exc_info[0].__name__}]"
    record.exc_info = record.exc_text = record.stack_info = None
    record._uki_scrubbed = (record.msg, record.args)  # noqa: SLF001


def install() -> None:
    global _ORIG_FACTORY  # noqa: PLW0603
    if _ORIG_FACTORY is not None:
        return
    _ORIG_FACTORY = logging.getLogRecordFactory()
    orig = _ORIG_FACTORY
    orig_make = logging.Logger.makeRecord

    def _factory(*a: Any, **k: Any) -> logging.LogRecord:
        record = orig(*a, **k)
        _scrub_record(record, _caller_constants())
        return record

    def _make_record(self: logging.Logger, *a: Any, **k: Any) -> logging.LogRecord:
        record = orig_make(self, *a, **k)
        _scrub_extras(record)  # `extra=` is applied after the factory ran
        return record

    logging.setLogRecordFactory(_factory)
    logging.Logger.makeRecord = _make_record  # type: ignore[method-assign]


class ScrubFilter(logging.Filter):
    """Handler- or logger-level check on every call; a no-op for records the factory scrubbed and nobody changed."""

    def filter(self, record: logging.LogRecord) -> bool:
        _scrub_record(record, frozenset())
        _scrub_extras(record)
        return True


def get_logger(name: str) -> logging.Logger:
    install()
    logger = logging.getLogger(name)
    if not any(isinstance(f, ScrubFilter) for f in logger.filters):
        logger.addFilter(ScrubFilter())
    return logger
