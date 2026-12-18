import ast
import io
import logging
from pathlib import Path

import pytest

from uki.core import logging_scrub
from uki.core.logging_scrub import get_logger

SRC = Path(__file__).resolve().parents[2] / "src" / "uki"
LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}


@pytest.fixture
def stream():
    logging_scrub.install()
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    root = logging.getLogger()
    root.addHandler(h)
    old = root.level
    root.setLevel(logging.DEBUG)
    yield buf
    root.removeHandler(h)
    root.setLevel(old)


def test_ascii_fstring_message_is_redacted(stream) -> None:
    pw = "hunter22"
    get_logger("uki.t").info(f"bad password {pw}")
    assert pw not in stream.getvalue()


def test_child_and_third_party_loggers_are_covered(stream) -> None:
    logging.getLogger("uki.ingest.pdf").info("value %s", "hunter22")
    leaked = "".join(["odd text ", "hunter", "22"])  # dynamic message, as a third-party library would build it
    logging.getLogger("pypdf").warning(leaked)
    assert "hunter22" not in stream.getvalue()


def test_exception_text_never_logged(stream) -> None:
    try:
        int("card 4111111111111111")
    except ValueError:
        get_logger("uki.t").exception("failed")
    out = stream.getvalue()
    assert "4111111111111111" not in out and "Traceback" not in out
    assert "ValueError" in out  # type name is allowed


def test_static_no_dynamic_log_templates() -> None:
    offenders = []
    for py in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in LOG_METHODS:  # noqa: SIM102
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"log", "logger", "_log"}
                    and node.args
                ):
                    first = node.args[0]
                    if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                        offenders.append(f"{py.name}:{node.lineno}")
    assert offenders == []


def test_filter_drops_diagnostics_attached_after_factory() -> None:
    record = get_logger("uki.t").makeRecord("uki.t", logging.INFO, "", 0, "ok", (), None)
    record.exc_text = record.stack_info = "private diagnostics"
    record.exc_info = (ValueError, ValueError("private"), None)
    logging_scrub.ScrubFilter().filter(record)
    assert "private" not in logging.Formatter().format(record)


def test_redaction_handles_unpaired_surrogates(stream) -> None:
    get_logger("uki.t").info("source %s", "private\ud800")
    assert "private" not in stream.getvalue()
    assert "<str:" in stream.getvalue()
