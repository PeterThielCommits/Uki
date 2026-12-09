"""Tamper-evident soak logs (ADR-0015) — the device-side recorder and the lab-side verifier for soak_night.v1.

Every sample is turned into a fixed-format text line (portable: plain printf-style formatting, no JSON
canonicalisation), chained with SHA-256 from a meta line, and the chain head plus an outcome line is MACed with
HMAC-SHA256 under a per-device key (Keychain / Android Keystore on the device; never in git). Editing, dropping,
inserting or reordering any sample, or changing meta (incl. `synthetic`, campaign) or the outcome, breaks
verification. The recorder rounds every number to its signed precision and the verifier rejects any value finer
than that, so the analyzer reads exactly what was signed. A key verifies only nights of the device it belongs to.
A signed manifest per (campaign, device) fixes the SET of nights, so leaving out a failing night is detected.
Limit: whoever holds the key can sign a fabricated night — the key must stay on the device (R23).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

from uki.core.errors import ErrorCode, UkiError
from uki.core.frozen import FrozenMap
from uki.core.schema import is_valid, is_valid_at

ALG = "hmac-sha256-chain-v1"
MANIFEST_ALG = "hmac-sha256-manifest-v1"
DOMAIN = b"uki-soak-v1\x00"
MIN_KEY_BYTES = 32
MAX_SAMPLES = 5000
KEY_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\Z")
OS_STATES: Mapping[str, frozenset[str]] = FrozenMap({
    "ios": frozenset({"nominal", "fair", "serious", "critical"}),  # ProcessInfo.ThermalState
    "android": frozenset({"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"}),  # THERMAL_STATUS_*
})  # fmt: skip
SAMPLE_FMT: Mapping[str, str] = FrozenMap({"t_s": ".3f", "tokens_per_s": ".6f", "thermal_headroom": ".4f",
                                           "battery_temp_c": ".3f", "battery_pct": ".3f", "rss_mb": ".3f",
                                           "duty": ".4f"})  # fmt: skip
META_FMT: Mapping[str, str] = FrozenMap({"ambient_c": ".3f"})
OUTCOME_FMT: Mapping[str, str] = FrozenMap({"duration_min": ".3f"})


class SecretKey:
    """Key bytes that never show up in repr, str, pickles or dataclasses.asdict output."""

    __slots__ = ("_b",)
    _b: bytes

    def __init__(self, raw: bytes) -> None:
        if len(raw) < MIN_KEY_BYTES or not any(raw):
            raise ValueError("soak log key must be >= 32 bytes and not all zero")
        object.__setattr__(self, "_b", bytes(raw))

    def reveal(self) -> bytes:
        return bytes(self._b)

    def __repr__(self) -> str:
        return "SecretKey(***)"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SecretKey) and hmac.compare_digest(self._b, other._b)

    __hash__ = None  # type: ignore[assignment]

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("SecretKey is immutable")

    def __reduce__(self) -> NoReturn:
        raise TypeError("SecretKey cannot be pickled")

    def __copy__(self) -> SecretKey:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> SecretKey:
        return self


@dataclass(frozen=True)
class DeviceKey:
    """Lab-side verification key, bound to the one device it may sign for (security review H1)."""

    device_id: str
    key: SecretKey


def _num(x: float | None, fmt: str) -> str:
    return "-" if x is None else format(float(x) + 0.0, fmt)  # +0.0: -0.0 -> 0.0 (a JSON "-0" parses as int 0)


def _exact(obj: Mapping[str, Any], fmts: Mapping[str, str]) -> bool:
    """Every formatted number must round-trip: the analyzer must read exactly what was signed (review M1)."""
    for k, fmt in fmts.items():
        v = obj.get(k)
        if v is not None and float(format(float(v), fmt)) != float(v):
            return False
    return True


def _rounded(obj: Mapping[str, Any], fmts: Mapping[str, str]) -> dict[str, Any]:
    """Round every signed number to its precision. The RAW value is checked first: a bool, a numeric string or a
    non-finite / overflowing number is refused (E_SCHEMA_INVALID), never coerced into a signed number."""
    out = dict(obj)
    for k, fmt in fmts.items():
        v = obj.get(k)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise _bad()
        try:
            f = float(v)
        except OverflowError:
            raise _bad() from None
        if not math.isfinite(f):
            raise _bad()
        out[k] = float(format(f, fmt))
    return out


def meta_line(m: Mapping[str, Any]) -> str:
    return "|".join([m["protocol"], m["device_id"], m["os"], m["os_version"], str(int(m["night_index"])),
                     m["model_step"], _num(m["ambient_c"], ".3f"), "1" if m["synthetic"] else "0",
                     str(int(m["planned_tokens"])), m["campaign_id"], m["started_at"]])  # fmt: skip


def sample_line(s: Mapping[str, Any]) -> str:
    f = SAMPLE_FMT
    return "|".join([_num(s["t_s"], f["t_s"]), _num(s["tokens_per_s"], f["tokens_per_s"]), s["thermal_state"],
                     _num(s.get("thermal_headroom"), f["thermal_headroom"]),
                     _num(s.get("battery_temp_c"), f["battery_temp_c"]), _num(s["battery_pct"], f["battery_pct"]),
                     "1" if s["charging"] else "0", _num(s["rss_mb"], f["rss_mb"]), _num(s.get("duty"), f["duty"])])  # fmt: skip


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


def _key_for(keys: Mapping[str, DeviceKey], key_id: Any, device_id: Any) -> bytes | None:
    dk = keys.get(key_id) if isinstance(key_id, str) else None
    return dk.key.reveal() if isinstance(dk, DeviceKey) and dk.device_id == device_id else None


@dataclass(frozen=True)
class SoakRecorder:
    """Immutable: `add` returns a new recorder. The chain head is kept incrementally."""

    meta: Mapping[str, Any]
    key_id: str
    key: SecretKey
    samples: tuple[Mapping[str, Any], ...] = ()
    head: bytes = b""

    @staticmethod
    def start(meta: Mapping[str, Any], key_id: str, key: bytes) -> SoakRecorder:
        if not KEY_ID.fullmatch(key_id):
            raise ValueError("bad key id")
        secret = SecretKey(key)
        m = _rounded(meta, META_FMT)
        if not is_valid_at("soak_night.v1", ("properties", "meta"), m):
            raise _bad()
        frozen = FrozenMap(m)
        return SoakRecorder(frozen, key_id, secret, (), _chain(frozen, ()))

    def add(self, sample: Mapping[str, Any]) -> SoakRecorder:
        s = _rounded(sample, SAMPLE_FMT)
        ok = is_valid_at("soak_night.v1", ("properties", "samples", "items"), s)
        ok = ok and s["thermal_state"] in OS_STATES[self.meta["os"]] and len(self.samples) < MAX_SAMPLES
        ok = ok and (not self.samples or s["t_s"] > self.samples[-1]["t_s"])
        if not ok:
            raise _bad()
        head = hashlib.sha256(self.head + sample_line(s).encode()).digest()
        return SoakRecorder(self.meta, self.key_id, self.key, (*self.samples, FrozenMap(s)), head)

    def finish(self, outcome: Mapping[str, Any]) -> dict[str, Any]:
        out = _rounded(outcome, OUTCOME_FMT)
        night = {"meta": dict(self.meta), "samples": [dict(s) for s in self.samples], "outcome": out,
                 "integrity": {"alg": ALG, "key_id": self.key_id, "n": len(self.samples), "chain_head": self.head.hex(),
                               "mac": _mac(self.key.reveal(), self.head, out).hex()}}  # fmt: skip
        if not is_valid("soak_night.v1", night):
            raise _bad()
        return night


def verify(night: Mapping[str, Any], keys: Mapping[str, DeviceKey]) -> bool:
    """True only if the log carries integrity data from the key of ITS device, every number is exactly at the
    signed precision, and both chain head and MAC match."""
    try:
        integ, meta = night["integrity"], night["meta"]
        key = _key_for(keys, integ["key_id"], meta["device_id"]) if integ["alg"] == ALG else None
        if key is None or integ["n"] != len(night["samples"]):
            return False
        exact = _exact(meta, META_FMT) and _exact(night["outcome"], OUTCOME_FMT)
        if not (exact and all(_exact(s, SAMPLE_FMT) for s in night["samples"])):
            return False
        head = _chain(meta, night["samples"])
        mac = _mac(key, head, night["outcome"])
        return hmac.compare_digest(head.hex(), integ["chain_head"]) and hmac.compare_digest(mac.hex(), integ["mac"])
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return False


def _manifest_mac(key: bytes, campaign_id: str, device_id: str, heads: Sequence[str]) -> str:
    body = "|".join([campaign_id, device_id, str(len(heads)), *heads]).encode()
    return hmac.new(key, DOMAIN + b"manifest\x00" + body, hashlib.sha256).hexdigest()


def sign_manifest(campaign_id: str, device_id: str, chain_heads: Sequence[str], *, key_id: str,
                  key: bytes) -> dict[str, Any]:  # fmt: skip
    """End of a campaign on the device: sign the ordered list of its nights' chain heads (night_index 0..n-1)."""
    m = {"alg": MANIFEST_ALG, "campaign_id": campaign_id, "device_id": device_id, "n": len(chain_heads),
         "chain_heads": list(chain_heads), "key_id": key_id,
         "mac": _manifest_mac(SecretKey(key).reveal(), campaign_id, device_id, chain_heads)}  # fmt: skip
    if not is_valid("soak_manifest.v1", m):
        raise _bad()
    return m


def verify_manifest(manifest: Mapping[str, Any], keys: Mapping[str, DeviceKey]) -> bool:
    try:
        if not is_valid("soak_manifest.v1", manifest) or manifest["n"] != len(manifest["chain_heads"]):
            return False
        key = _key_for(keys, manifest["key_id"], manifest["device_id"])
        if key is None:
            return False
        want = _manifest_mac(key, manifest["campaign_id"], manifest["device_id"], manifest["chain_heads"])
        return hmac.compare_digest(want, manifest["mac"])
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return False
