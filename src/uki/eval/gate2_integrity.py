"""Gate 2 evidence integrity (ADR-0015, security review): device-bound verification keys and the SET of nights.

- keys file: {key_id: {"device_id": ..., "key": hex}} kept outside git, owner-only permissions, no duplicate ids,
  no key shared by two ids, no all-zero keys;
- per device the analyzed nights must be night_index 0..N-1 of one campaign (no gaps), and — when signing is
  required — exactly the nights listed, in order, in a manifest the device signed with its own key.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from uki.core.errors import ErrorCode, UkiError
from uki.core.fsutil import read_capped
from uki.runtime.soaklog import KEY_ID, DeviceKey, SecretKey, verify_manifest

_HEX_KEY = re.compile(r"^[0-9a-f]{64,256}\Z")
MAX_FILE_BYTES = 64 * 1024


def _invalid(**detail: int) -> NoReturn:
    raise UkiError(ErrorCode.E_SCHEMA_INVALID, {"errors": 1, **detail})


def _no_dupes(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON name")
    return dict(pairs)


def _read_json(path: Path) -> Any:
    def reject(_: str) -> NoReturn:
        raise ValueError("non-finite number")

    try:
        return json.loads(read_capped(path, MAX_FILE_BYTES).decode("utf-8"), object_pairs_hook=_no_dupes,
                          parse_constant=reject)  # fmt: skip
    except (UkiError, ValueError, RecursionError):
        _invalid()


def load_keys(path: Path) -> dict[str, DeviceKey]:
    """Verification keys, each bound to one device (review H1). Group/world-readable files are refused."""
    try:
        mode = os.stat(path, follow_symlinks=False).st_mode
    except OSError:
        _invalid()
    if not stat.S_ISREG(mode) or mode & 0o077:
        _invalid(mode=stat.S_IMODE(mode))
    raw = _read_json(path)
    if not isinstance(raw, dict) or not raw:
        _invalid()
    out: dict[str, DeviceKey] = {}
    for key_id, entry in raw.items():
        if not (isinstance(entry, dict) and set(entry) == {"device_id", "key"} and KEY_ID.fullmatch(key_id)):
            _invalid()
        dev, hexkey = entry["device_id"], entry["key"]
        if not (
            isinstance(dev, str) and KEY_ID.fullmatch(dev) and isinstance(hexkey, str) and _HEX_KEY.fullmatch(hexkey)
        ):
            _invalid()
        try:
            out[key_id] = DeviceKey(dev, SecretKey(bytes.fromhex(hexkey)))
        except ValueError:
            _invalid()
    secrets = [dk.key for dk in out.values()]
    if any(a == b for i, a in enumerate(secrets) for b in secrets[i + 1 :]):
        _invalid()  # one key under two ids would sign for two devices
    return out


def load_manifest(path: Path) -> dict[str, Any]:
    raw = _read_json(path)
    if not isinstance(raw, dict):
        _invalid()
    return raw


def set_failures(nights: Sequence[Mapping[str, Any]], manifests: Sequence[Mapping[str, Any]],
                 keys: Mapping[str, DeviceKey], require_signed: bool) -> list[str]:  # fmt: skip
    """Failures of one device's night SET (nights already deduplicated, any order)."""
    if not nights:
        return []
    fails: list[str] = []
    ordered = sorted(nights, key=lambda n: int(n["meta"]["night_index"]))
    if [int(n["meta"]["night_index"]) for n in ordered] != list(range(len(ordered))):
        fails.append("night_gap")  # a night left out of the set (review H2)
    campaigns = {n["meta"]["campaign_id"] for n in ordered}
    if len(campaigns) > 1:
        fails.append("mixed_campaigns")
    if require_signed:
        dev, camp = ordered[0]["meta"]["device_id"], next(iter(campaigns))
        heads = [n.get("integrity", {}).get("chain_head") for n in ordered]
        signed = [m for m in manifests if m.get("device_id") == dev and m.get("campaign_id") == camp
                  and verify_manifest(m, keys)]  # fmt: skip
        if len(campaigns) > 1 or len(signed) != 1 or signed[0]["chain_heads"] != heads:
            fails.append("manifest_mismatch")
    return fails


TOL = 0.01  # a measured duty may jitter around the commanded one (review H2: +0.5 % jitter); violations are gross
PERSIST = 2  # consecutive offending samples: a single sample at a state transition is not evidence
TPS_EPS = 1e-3  # tokens/s below this count as "no compute" (own unit, not the duty tolerance)
# Effective tolerance: the transition allowance plus PERSIST means a violation must last 3 samples (≈ 90 s at the 30 s
# cadence) to be flagged; shorter or alternating patterns are not caught (R23 residual, documented in ADR-0015).


def _offends(prev: Mapping[str, Any] | None, cur: Mapping[str, Any], table: Mapping[str, float]) -> bool:
    """Alignment contract (ADR-0015): state, duty and rate of sample i describe [t_i, t_i+1). At a transition the
    recorder may still report the previous interval's duty/rate, so the previous sample's allowance also counts."""
    states = [cur["thermal_state"]] + ([prev["thermal_state"]] if prev else [])
    if any(st not in table for st in states):
        return False  # wrong-OS words are thermal_state_os_mismatch already
    allowed = max(table[st] for st in states)
    duties = [x.get("duty") for x in ([cur, prev] if prev else [cur])]
    duty, tps = cur.get("duty"), float(cur["tokens_per_s"])
    if duty is not None and float(duty) > allowed + TOL:
        return True
    logged = [float(x) for x in duties if x is not None]
    paused = bool(logged) and max(logged) <= TOL
    return tps > TPS_EPS and (allowed == 0.0 or paused)


def governor_failures(samples: Sequence[Mapping[str, Any]], table: Mapping[str, float]) -> list[str]:
    """Physical/governor invariants a fabricated or patched night tends to break (R23 residual): duty above what the
    OS state allows (pinned table, criteria `allowed_duty`), tokens at duty 0 or in a state where the governor never
    computes. Must persist for PERSIST samples (review H2: no verdict from one transition sample)."""
    run = 0
    for k, cur in enumerate(samples):
        run = run + 1 if _offends(samples[k - 1] if k else None, cur, table) else 0
        if run >= PERSIST:
            return ["governor_violation"]
    return []
