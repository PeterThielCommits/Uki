"""Resource limits for untrusted files (section 6.2)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_file_bytes: int = 64 * 1024 * 1024
    max_messages: int = 500_000
    max_pdf_pages: int = 2_000
    max_zip_entries: int = 2_000
    max_zip_uncompressed: int = 50 * 1024 * 1024
    max_zip_ratio: float = 100.0
    max_json_depth: int = 64
