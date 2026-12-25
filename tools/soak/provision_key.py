"""Provision a soak-log key for one phone (ADR-0015): generate, keep the lab copy, push the one-time file to the phone.

The phone imports the key into the Android Keystore (it can sign, never read it back) and deletes the pushed file.
The lab copy goes to a keys file outside git (`*keys*.json` is ignored), mode 600, in the format
`benchmarks/gate2_analyze.py --keys` reads: {key_id: {"device_id": ..., "key": hex}}.

    python tools/soak/provision_key.py --device-id d4-android-mid-kz --push
    python tools/soak/provision_key.py --device-id d4-android-mid-kz --out /tmp/prov   # push by hand

Whoever holds a key can sign a fabricated night (R23): keep the keys file on one lab machine, never in chat or git.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}\Z")
PACKAGE = "online.getuki.night"
PHONE_DIR = f"/sdcard/Android/data/{PACKAGE}/files/"
PROVISION_NAME = "soak-provision.keys.json"  # matches DeviceKeys.PROVISION_FILE in the app


def write_private(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(data)
    os.chmod(path, 0o600)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device-id", required=True, help="the phone's id, same as in the app and configs/devices")
    ap.add_argument("--key-id", help="default: <device-id>-k1")
    ap.add_argument("--keys", type=Path, default=Path("data/soak/keys.json"), help="lab keys file (not in git)")
    ap.add_argument("--out", type=Path, help="directory for the provisioning file instead of pushing it")
    ap.add_argument("--push", action="store_true", help="adb push the provisioning file to the phone, then delete it")
    ap.add_argument("--force", action="store_true", help="replace an existing key id")
    a = ap.parse_args()

    key_id = a.key_id or f"{a.device_id}-k1"
    if not (ID.fullmatch(a.device_id) and ID.fullmatch(key_id)):
        print("device id and key id: lowercase letters, digits, . _ - (up to 64)", file=sys.stderr)
        return 2
    if not a.push and a.out is None:
        print("choose --push (adb) or --out DIR", file=sys.stderr)
        return 2

    keys = json.loads(a.keys.read_text(encoding="utf-8")) if a.keys.exists() else {}
    if key_id in keys and not a.force:
        print(f"{key_id} already exists in {a.keys}; use --force or another --key-id", file=sys.stderr)
        return 2
    key = secrets.token_bytes(32)
    keys[key_id] = {"device_id": a.device_id, "key": key.hex()}
    write_private(a.keys, json.dumps(keys, indent=2, sort_keys=True) + "\n")

    payload = json.dumps({"key_id": key_id, "device_id": a.device_id, "key": key.hex()})
    if a.push:
        adb = shutil.which("adb")
        if adb is None:
            print("adb not found; install platform-tools or use --out", file=sys.stderr)
            return 2
        with tempfile.TemporaryDirectory() as tmp:
            prov = Path(tmp) / PROVISION_NAME
            write_private(prov, payload)
            subprocess.run([adb, "push", str(prov), PHONE_DIR + PROVISION_NAME], check=True)
        print(f"pushed {key_id}; open Uki Night on the phone: it imports the key and deletes the file")
    else:
        prov = a.out / PROVISION_NAME
        write_private(prov, payload)
        print(f"wrote {prov}; push it to {PHONE_DIR} and delete the local copy")
    print(f"lab copy: {a.keys} (key id {key_id}, device {a.device_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
