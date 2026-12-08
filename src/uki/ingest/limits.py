"""Resource limits and wall-clock budget for untrusted files (section 6.2)."""

from __future__ import annotations

import time
from dataclasses import dataclass

from uki.core.errors import ErrorCode, UkiError


@dataclass(frozen=True)
class Limits:
    max_file_bytes: int = 64 * 1024 * 1024
    max_json_bytes: int = 16 * 1024 * 1024  # json.loads costs ~25x RAM; streaming parser is Stage 2
    max_messages: int = 500_000
    max_pdf_pages: int = 2_000
    max_zip_entries: int = 2_000
    max_zip_uncompressed: int = 50 * 1024 * 1024
    max_zip_ratio: float = 100.0
    max_cells: int = 100_000
    max_chars: int = 2_000_000
    max_seconds: float = 30.0  # per file; true isolation (subprocess + RLIMIT) is Stage 2


class Deadline:
    def __init__(self, seconds: float) -> None:
        self._end = time.monotonic() + seconds

    def check(self) -> None:
        if time.monotonic() > self._end:
            raise UkiError(ErrorCode.E_BUDGET_EXCEEDED)
