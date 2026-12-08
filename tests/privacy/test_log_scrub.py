import logging

import pytest

from uki.core.logging_scrub import ScrubFilter, get_logger, scrub_message

CANARIES = [f"CANARY-{i:03d}-пароль-құпия-{i * 7919}" for i in range(60)]


@pytest.mark.parametrize("canary", CANARIES)
def test_user_text_args_never_reach_log(canary: str, caplog: pytest.LogCaptureFixture) -> None:
    log = get_logger("uki.test")
    with caplog.at_level(logging.INFO, logger="uki.test"):
        log.info("parsed record text=%s len=%d", canary, len(canary))
    out = "\n".join(r.getMessage() for r in caplog.records)
    assert canary not in out
    assert "len=" in out


def test_scrub_keeps_numbers_and_hashes_only() -> None:
    msg = scrub_message("n=%d src=%s", (5, "Мой пароль 1234"))
    assert "Мой пароль" not in msg
    assert "n=5" in msg
    assert msg.count("<str:") == 1


def test_filter_attached_to_uki_logger() -> None:
    log = get_logger("uki.other")
    assert any(isinstance(f, ScrubFilter) for f in log.filters)


def test_fstring_messages_with_cyrillic_are_redacted(caplog: pytest.LogCaptureFixture) -> None:
    log = get_logger("uki.test2")
    with caplog.at_level(logging.INFO, logger="uki.test2"):
        log.info(f"oops {CANARIES[0]}")
    assert CANARIES[0] not in caplog.text
