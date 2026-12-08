"""run_id = <YYYYMMDD>-<git_sha7>-<cfg_hash6> (section 4.5)."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess  # noqa: S404 - only `git rev-parse`, fixed argv
from collections.abc import Mapping
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def config_hash(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()


def git_sha() -> str:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=10,  # noqa: S607
        )
    except (OSError, subprocess.SubprocessError):
        return "nogit00"
    return out.stdout.strip() or "nogit00"


def make_run_id(cfg: Mapping[str, Any], git_sha: str | None = None, date: str | None = None) -> str:
    sha = (git_sha or globals()["git_sha"]())[:7]
    day = date or _dt.datetime.now(_dt.UTC).strftime("%Y%m%d")
    return f"{day}-{sha}-{config_hash(cfg)[:6]}"
