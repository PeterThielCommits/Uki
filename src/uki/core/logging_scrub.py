"""Logging that cannot carry user text (I-2).

Every string argument is replaced by `<str:len=N,h=xxxxxxxx>`; messages that already contain
non-ASCII letters (e.g. f-strings with user text) are replaced wholesale. Numbers pass through.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

_LETTERS_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def _redact(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
    return f"<str:len={len(value)},h={digest}>"


def _safe_arg(arg: Any) -> Any:
    if isinstance(arg, (bool, int, float)):
        return arg
    return _redact(str(arg))


def scrub_message(msg: str, args: tuple[Any, ...]) -> str:
    template = msg if not _LETTERS_NON_ASCII.search(msg) else _redact(msg)
    safe = tuple(_safe_arg(a) for a in args)
    try:
        return template % safe if safe else template
    except (TypeError, ValueError):
        return _redact(template)


class ScrubFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args if isinstance(record.args, tuple) else ((record.args,) if record.args else ())
        record.msg = scrub_message(str(record.msg), args)
        record.args = ()
        return True


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not any(isinstance(f, ScrubFilter) for f in logger.filters):
        logger.addFilter(ScrubFilter())
    return logger
