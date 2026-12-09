"""Review 3: log scrubber — reversible hash, extra= fields, makeLogRecord, numeric PII."""

from __future__ import annotations

import hashlib
import io
import logging
import re

import pytest

from uki.core.logging_scrub import get_logger, scrub_message

SECRET = "пароль Zx9vbn7Q"


def _capture(name: str, fmt: str = "%(message)s") -> tuple[logging.Logger, io.StringIO]:
    log = get_logger(name)
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(logging.Formatter(fmt))
    log.handlers = [handler]
    log.setLevel(logging.INFO)
    log.propagate = False
    return log, buf


def test_digest_is_not_plain_sha256_prefix() -> None:
    msg = scrub_message("otp=%s", ("482913",))
    digest = re.search(r"h=([0-9a-f]+)", msg)
    assert digest is None or digest.group(1) != hashlib.sha256(b"482913").hexdigest()[:8]


def test_digest_still_equal_for_equal_values_within_process() -> None:
    assert scrub_message("%s", ("abc",)) == scrub_message("%s", ("abc",))


def test_extra_fields_are_redacted() -> None:
    log, buf = _capture("uki.r3.extra", "%(message)s | %(user_text)s")
    log.info("import done", extra={"user_text": SECRET})
    assert "Zx9vbn7Q" not in buf.getvalue()
    assert "import done" in buf.getvalue()


def test_extra_fields_redacted_for_third_party_logger() -> None:
    get_logger("uki.r3.install")
    log = logging.getLogger("thirdparty.r3")
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(logging.Formatter("%(message)s | %(payload)s"))
    log.handlers = [handler]
    log.setLevel(logging.INFO)
    log.propagate = False
    log.info("x", extra={"payload": {"iin": "900101300007"}})
    assert "900101300007" not in buf.getvalue()


def test_make_log_record_is_rescrubbed() -> None:
    log, buf = _capture("uki.r3.mlr")
    rec = logging.makeLogRecord({"msg": "user said %s", "args": (SECRET,), "name": "uki.r3.mlr", "levelno": 20})
    log.handle(rec)
    assert "Zx9vbn7Q" not in buf.getvalue()


def test_record_changed_after_scrub_is_rescrubbed() -> None:
    log, buf = _capture("uki.r3.changed")

    class Mutator(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.msg, record.args = "late %s", (SECRET,)
            return True

    log.handlers[0].addFilter(Mutator())
    from uki.core.logging_scrub import ScrubFilter

    log.handlers[0].addFilter(ScrubFilter())
    log.info("hello")
    assert "Zx9vbn7Q" not in buf.getvalue()


@pytest.mark.parametrize("value", [900101300007, 4400430123456789, 77012345678, 1234567, 77012345678.0])
def test_long_numbers_are_redacted(value: float) -> None:
    out = scrub_message("v=%s", (value,))
    assert str(int(value)) not in out


def test_long_number_with_d_format_keeps_template() -> None:
    out = scrub_message("count=%d iin=%d", (5, 900101300007))
    assert "count=5" in out and "900101300007" not in out


def test_small_numbers_still_pass() -> None:
    assert scrub_message("n=%d rate=%.2f", (123456, 0.5)) == "n=123456 rate=0.50"
