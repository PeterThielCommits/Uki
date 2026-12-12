"""Typed errors. Messages carry codes and numeric counts only, never user data."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType


class ErrorCode(StrEnum):
    # night-cycle abort reasons (closed list, Appendix A.7)
    E_NOT_CHARGING = "E_NOT_CHARGING"
    E_USER_ACTIVE = "E_USER_ACTIVE"
    E_THERMAL_CRITICAL = "E_THERMAL_CRITICAL"
    E_LOW_BATTERY = "E_LOW_BATTERY"
    E_LOW_STORAGE = "E_LOW_STORAGE"
    E_LOW_MEMORY = "E_LOW_MEMORY"
    E_OS_EXPIRED = "E_OS_EXPIRED"
    E_WINDOW_EXHAUSTED = "E_WINDOW_EXHAUSTED"
    E_DATA_INSUFFICIENT = "E_DATA_INSUFFICIENT"
    E_PII_GATE_FAILED = "E_PII_GATE_FAILED"
    E_DATASET_INVALID = "E_DATASET_INVALID"
    E_CHECKPOINT_CORRUPT = "E_CHECKPOINT_CORRUPT"
    E_ADAPTER_INCOMPATIBLE = "E_ADAPTER_INCOMPATIBLE"
    E_GUARD_FAILED_GENERAL = "E_GUARD_FAILED_GENERAL"
    E_GUARD_FAILED_LEAK = "E_GUARD_FAILED_LEAK"
    E_GUARD_FAILED_FORMAT = "E_GUARD_FAILED_FORMAT"
    E_BACKEND_ERROR = "E_BACKEND_ERROR"
    E_COMPANION_UNREACHABLE = "E_COMPANION_UNREACHABLE"
    E_CANCELLED_BY_USER = "E_CANCELLED_BY_USER"
    # library-level codes (not night abort reasons)
    E_SCHEMA_INVALID = "E_SCHEMA_INVALID"
    E_PARSE_FAILED = "E_PARSE_FAILED"
    E_FILE_TOO_LARGE = "E_FILE_TOO_LARGE"
    E_UNSUPPORTED = "E_UNSUPPORTED"
    E_OWNER_UNKNOWN = "E_OWNER_UNKNOWN"
    E_UNSAFE_ARCHIVE = "E_UNSAFE_ARCHIVE"
    E_BUDGET_EXCEEDED = "E_BUDGET_EXCEEDED"
    E_EXPORT_TRUNCATED = "E_EXPORT_TRUNCATED"  # file cut off mid-way: complete part imported, the rest is lost


_KEY = re.compile(r"[a-z_][a-z0-9_]{0,31}")

_ALL_CODES = list(ErrorCode)
# every code declared before the first library-level one (E_SCHEMA_INVALID); no magic count to keep in step
NIGHT_ABORT_REASONS = frozenset(_ALL_CODES[: _ALL_CODES.index(ErrorCode.E_SCHEMA_INVALID)])


class UkiError(Exception):
    """Error with a closed code and numeric-only details (no user data can leak via str())."""

    def __init__(self, code: ErrorCode, detail_counts: Mapping[str, int | float] | None = None) -> None:
        details = dict(detail_counts or {})
        for key, value in details.items():
            if not isinstance(key, str) or not _KEY.fullmatch(key):
                raise TypeError("detail key must match ^[a-z_][a-z0-9_]{0,31}$")  # keys are code, never data
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("detail values must be numeric")
        self.code = code
        self.detail_counts: Mapping[str, int | float] = MappingProxyType(details)
        super().__init__(self._render())

    def _render(self) -> str:
        if not self.detail_counts:
            return self.code.value
        inner = ", ".join(f"{k}={v}" for k, v in sorted(self.detail_counts.items()))
        return f"{self.code.value} ({inner})"
