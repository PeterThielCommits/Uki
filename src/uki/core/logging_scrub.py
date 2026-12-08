"""Logging that cannot carry user text (I-2).

`install()` wraps the LogRecord factory, so *every* logger in the process (uki.*, children, third-party
libraries such as pypdf) is covered, not one named logger:
  * arguments are always replaced by `<str:len=N,h=xxxxxxxx>` (numbers pass through);
  * a message template is trusted only if it equals a string constant of the calling code object, which
    f-strings and concatenations never do; any other message is replaced wholesale;
  * exception text, tracebacks and stack info are dropped, only the exception type name is kept.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from collections.abc import Callable
from types import FrameType
from typing import Any

_NON_ASCII = re.compile(r"[^\x00-\x7f]")
_ORIG_FACTORY: Callable[..., logging.LogRecord] | None = None
_SKIP_FILES = {logging.__file__, __file__}


def _redact(value: str, kind: str = "str") -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"<{kind}:len={len(value)},h={digest}>"


def _safe_arg(arg: Any) -> Any:
    return arg if isinstance(arg, (bool, int, float)) else _redact(str(arg))


def scrub_message(msg: str, args: tuple[Any, ...]) -> str:
    """Pure helper: redact args; redact a template that carries non-ASCII text."""
    template = msg if not _NON_ASCII.search(msg) else _redact(msg)
    safe = tuple(_safe_arg(a) for a in args)
    try:
        return template % safe if safe else template
    except (TypeError, ValueError):
        return _redact(template)


def _caller_constants() -> frozenset[str]:
    frame: FrameType | None = sys._getframe(2)  # noqa: SLF001 - skip _factory and LogRecord machinery
    while frame is not None and frame.f_code.co_filename in _SKIP_FILES:
        frame = frame.f_back
    if frame is None:
        return frozenset()
    return frozenset(c for c in frame.f_code.co_consts if isinstance(c, str))


def _scrub_record(record: logging.LogRecord, trusted: frozenset[str]) -> None:
    if getattr(record, "_uki_scrubbed", False):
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
    record._uki_scrubbed = True  # noqa: SLF001


def install() -> None:
    global _ORIG_FACTORY  # noqa: PLW0603
    if _ORIG_FACTORY is not None:
        return
    _ORIG_FACTORY = logging.getLogRecordFactory()
    orig = _ORIG_FACTORY

    def _factory(*a: Any, **k: Any) -> logging.LogRecord:
        record = orig(*a, **k)
        _scrub_record(record, _caller_constants())
        return record

    logging.setLogRecordFactory(_factory)


class ScrubFilter(logging.Filter):
    """Kept for handler-level use; the factory has already scrubbed records (idempotent)."""

    def filter(self, record: logging.LogRecord) -> bool:
        _scrub_record(record, frozenset())
        return True


def get_logger(name: str) -> logging.Logger:
    install()
    logger = logging.getLogger(name)
    if not any(isinstance(f, ScrubFilter) for f in logger.filters):
        logger.addFilter(ScrubFilter())
    return logger
