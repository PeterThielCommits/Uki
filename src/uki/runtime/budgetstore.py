"""Per-device persistence of the calibrated hot-run budget (ADR-0014 addendum): reference behaviour for the ports.

The next night starts from the stored budget (`GovernorState.start(..., carried_budget_s=...)`). Fail-safe: a missing,
corrupt, foreign (other device) or out-of-range file yields None, so the night starts uncalibrated — cautious first run
and the initial budget — never with a guessed value.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from uki.core.errors import UkiError
from uki.core.fsutil import atomic_write, read_capped

VERSION = 1
MAX_BYTES = 4096
MAX_BUDGET_S = 24 * 3600.0
_DEVICE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\Z")


def _check(device_id: str, budget_s: float) -> None:
    if not _DEVICE.fullmatch(device_id):
        raise ValueError("bad device_id")
    if isinstance(budget_s, bool) or not isinstance(budget_s, int | float) or not math.isfinite(budget_s) \
            or not 0 < budget_s <= MAX_BUDGET_S:  # fmt: skip
        raise ValueError("budget_s must be a finite number in (0, 86400]")


def save_budget(path: Path, device_id: str, budget_s: float) -> None:
    _check(device_id, budget_s)
    data = {"v": VERSION, "device_id": device_id, "budget_s": float(budget_s)}
    atomic_write(path, json.dumps(data, sort_keys=True).encode("utf-8"))


def load_budget(path: Path, device_id: str) -> float | None:
    if not _DEVICE.fullmatch(device_id):
        raise ValueError("bad device_id")  # the caller's own mistake is loud; only the FILE is untrusted
    try:
        raw = json.loads(read_capped(path, MAX_BYTES).decode("utf-8"))
    except (UkiError, ValueError, OSError):
        return None
    if not isinstance(raw, dict) or set(raw) != {"v", "device_id", "budget_s"} or type(raw["v"]) is not int \
            or raw["v"] != VERSION:  # fmt: skip
        return None
    if raw["device_id"] != device_id:
        return None  # a copied file from another device would carry its thermal behaviour
    try:
        _check(device_id, raw["budget_s"])
    except (ValueError, OverflowError, TypeError):  # e.g. a 400-digit integer overflows math.isfinite
        return None
    return float(raw["budget_s"])
