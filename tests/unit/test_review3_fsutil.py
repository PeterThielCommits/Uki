"""Review 3: read_capped refuses FIFOs and devices without blocking (open(2) on a FIFO waits for a writer)."""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from uki.core.errors import UkiError
from uki.core.fsutil import read_capped
from uki.eval.gate2 import load_night

pytestmark = pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "mkfifo"), reason="POSIX FIFOs")


class _Hang(Exception):
    pass


@pytest.fixture
def watchdog() -> Iterator[None]:
    def boom(*_: object) -> None:
        raise _Hang

    old = signal.signal(signal.SIGALRM, boom)
    signal.alarm(3)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def test_fifo_is_refused_without_blocking(tmp_path: Path, watchdog: None) -> None:
    fifo = tmp_path / "night-0.json"
    os.mkfifo(fifo)
    with pytest.raises(UkiError):
        read_capped(fifo, 1024)
    with pytest.raises(UkiError):
        load_night(fifo)  # the Gate 2 analyzer globs night-*.json


def test_character_device_is_refused(watchdog: None) -> None:
    with pytest.raises(UkiError):
        read_capped(Path("/dev/zero"), 1024)


def test_regular_file_and_symlink_behaviour_is_unchanged(tmp_path: Path) -> None:
    f = tmp_path / "a.json"
    f.write_bytes(b"{}")
    assert read_capped(f, 10) == b"{}"
    link = tmp_path / "l.json"
    link.symlink_to(f)
    with pytest.raises(UkiError):
        read_capped(link, 10)
    with pytest.raises(UkiError):
        read_capped(f, 1)
    with pytest.raises(UkiError):
        read_capped(tmp_path / "missing.json", 10)
