"""Safe file primitives: atomic replace via an unpredictable O_EXCL temp file (no symlink following), and
size-capped reads that refuse symlinks."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

from uki.core.errors import ErrorCode, UkiError


def atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")  # O_EXCL, 0o600
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def read_capped(path: Path, max_bytes: int) -> bytes:
    """Read a regular file (never a symlink / FIFO / device) of at most `max_bytes`. Never blocks: open(2) on a FIFO
    waits for a writer, so the type is checked before opening and the open itself is non-blocking (a swap between the
    check and the open is caught by the fstat below)."""
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT) from None
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT, {"bytes": st.st_size})
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT, {"bytes": len(data)})
    return data
