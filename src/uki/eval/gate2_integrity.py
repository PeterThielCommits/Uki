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
from uki.runtime.thermal import ANDROID, IOS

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


_DUTY = {"ios": IOS.duty, "android": ANDROID.duty}
_EPS = 1e-6


def governor_failures(samples: Sequence[Mapping[str, Any]], os_name: str) -> list[str]:
    """Physical/governor invariants a fabricated or patched night tends to break (R23 residual): the duty never
    exceeds what the OS state allows (the governor's own rule), and no tokens are produced while the logged duty is
    0 or the OS reports a state in which the governor never computes (critical and hotter)."""
    table = _DUTY[os_name]
    for smp in samples:
        allowed = table.get(smp["thermal_state"], 0.0)
        duty, tps = smp.get("duty"), float(smp["tokens_per_s"])
        if duty is not None and float(duty) > allowed + _EPS:
            return ["governor_violation"]
        if tps > _EPS and (allowed == 0.0 or (duty is not None and float(duty) <= _EPS)):
            return ["governor_violation"]
    return []
