"""Tamper-evident soak logs (ADR-0015) — the device-side recorder and the lab-side verifier for soak_night.v1.

Every sample is turned into a fixed-format text line (portable: plain printf-style formatting, no JSON
canonicalisation), chained with SHA-256 from a meta line, and the chain head plus an outcome line is MACed with
HMAC-SHA256 under a per-device key (Keychain / Android Keystore on the device; never in git). Editing, dropping,
inserting or reordering any sample, or changing meta (incl. `synthetic`) or the outcome, breaks verification.
Limit: whoever holds the key can sign a fabricated night — the key must stay on the device (R23).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from uki.core.errors import ErrorCode, UkiError
from uki.core.frozen import FrozenMap
from uki.core.schema import is_valid, is_valid_at

ALG = "hmac-sha256-chain-v1"
DOMAIN = b"uki-soak-v1\x00"
MIN_KEY_BYTES = 32
MAX_SAMPLES = 5000
KEY_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
OS_STATES: Mapping[str, frozenset[str]] = FrozenMap({
    "ios": frozenset({"nominal", "fair", "serious", "critical"}),  # ProcessInfo.ThermalState
    "android": frozenset({"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"}),  # THERMAL_STATUS_*
})  # fmt: skip


def _num(x: float | None, fmt: str) -> str:
    return "-" if x is None else format(float(x), fmt)


def meta_line(m: Mapping[str, Any]) -> str:
    return "|".join([m["protocol"], m["device_id"], m["os"], m["os_version"], str(int(m["night_index"])),
                     m["model_step"], _num(m["ambient_c"], ".3f"), "1" if m["synthetic"] else "0",
                     str(int(m["planned_tokens"]))])  # fmt: skip


def sample_line(s: Mapping[str, Any]) -> str:
    return "|".join([_num(s["t_s"], ".3f"), _num(s["tokens_per_s"], ".6f"), s["thermal_state"],
                     _num(s.get("thermal_headroom"), ".4f"), _num(s.get("battery_temp_c"), ".3f"),
                     _num(s["battery_pct"], ".3f"), "1" if s["charging"] else "0", _num(s["rss_mb"], ".3f"),
                     _num(s.get("duty"), ".4f")])  # fmt: skip


def outcome_line(o: Mapping[str, Any]) -> str:
    return "|".join(["1" if o["completed"] else "0", _num(o["duration_min"], ".3f"), str(int(o["tokens_trained"])),
                     o["abort_reason"] or "-"])  # fmt: skip


def _chain(meta: Mapping[str, Any], samples: Any) -> bytes:
    h = hashlib.sha256(DOMAIN + meta_line(meta).encode()).digest()
    for s in samples:
        h = hashlib.sha256(h + sample_line(s).encode()).digest()
    return h


def _mac(key: bytes, head: bytes, outcome: Mapping[str, Any]) -> bytes:
    return hmac.new(key, DOMAIN + b"mac\x00" + head + outcome_line(outcome).encode(), hashlib.sha256).digest()


def _bad() -> UkiError:
    return UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1})


@dataclass(frozen=True)
class SoakRecorder:
    """Immutable: `add` returns a new recorder. The chain head is kept incrementally."""

    meta: Mapping[str, Any]
    key_id: str
    key: bytes = field(repr=False)
    samples: tuple[Mapping[str, Any], ...] = ()
    head: bytes = b""

    @staticmethod
    def start(meta: Mapping[str, Any], key_id: str, key: bytes) -> SoakRecorder:
        if len(key) < MIN_KEY_BYTES:
            raise ValueError("soak log key must be at least 32 bytes")
        if not KEY_ID.fullmatch(key_id):
            raise ValueError("bad key id")
        if not is_valid_at("soak_night.v1", ("properties", "meta"), dict(meta)):
            raise _bad()
        frozen = FrozenMap(meta)
        return SoakRecorder(frozen, key_id, bytes(key), (), _chain(frozen, ()))

    def add(self, sample: Mapping[str, Any]) -> SoakRecorder:
        s = dict(sample)
        ok = is_valid_at("soak_night.v1", ("properties", "samples", "items"), s)
        ok = ok and all(math.isfinite(v) for v in s.values() if isinstance(v, float))
        ok = ok and s["thermal_state"] in OS_STATES[self.meta["os"]] and len(self.samples) < MAX_SAMPLES
        ok = ok and (not self.samples or s["t_s"] > self.samples[-1]["t_s"])
        if not ok:
            raise _bad()
        head = hashlib.sha256(self.head + sample_line(s).encode()).digest()
        return SoakRecorder(self.meta, self.key_id, self.key, (*self.samples, FrozenMap(s)), head)

    def finish(self, outcome: Mapping[str, Any]) -> dict[str, Any]:
        night = {"meta": dict(self.meta), "samples": [dict(s) for s in self.samples], "outcome": dict(outcome),
                 "integrity": {"alg": ALG, "key_id": self.key_id, "n": len(self.samples), "chain_head": self.head.hex(),
                               "mac": _mac(self.key, self.head, outcome).hex()}}  # fmt: skip
        if not is_valid("soak_night.v1", night):
            raise _bad()
        return night


def verify(night: Mapping[str, Any], keys: Mapping[str, bytes]) -> bool:
    """True only if the log carries integrity data, its key is known and both chain head and MAC match."""
    try:
        integ = night["integrity"]
        key = keys.get(integ["key_id"]) if integ["alg"] == ALG else None
        if key is None or integ["n"] != len(night["samples"]):
            return False
        head = _chain(night["meta"], night["samples"])
        mac = _mac(key, head, night["outcome"])
        return hmac.compare_digest(head.hex(), integ["chain_head"]) and hmac.compare_digest(mac.hex(), integ["mac"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
