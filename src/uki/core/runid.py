"""run_id = <YYYYMMDD>-<git_sha7>-<cfg_hash6> (section 4.5)."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess  # noqa: S404 - only `git rev-parse`, fixed argv
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def config_hash(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()


def repo_root() -> Path | None:
    """The git checkout this code runs from (None for an installed copy). Provenance is anchored here, never to
    the caller's working directory: from another repository `git rev-parse HEAD` names THAT repository's commit."""
    root = Path(__file__).resolve().parents[3]
    return root if (root / ".git").exists() else None


def git_sha() -> str:
    root = repo_root()
    if root is None:
        return "nogit00"
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(root), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "nogit00"
    return out.stdout.strip() or "nogit00"


def make_run_id(cfg: Mapping[str, Any], git_sha: str | None = None, date: str | None = None) -> str:
    sha = (git_sha or globals()["git_sha"]())[:7]
    day = date or _dt.datetime.now(_dt.UTC).strftime("%Y%m%d")
    return f"{day}-{sha}-{config_hash(cfg)[:6]}"
