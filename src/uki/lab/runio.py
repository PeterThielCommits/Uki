"""Write reproducible run artifacts: reports/<run_id>/{config.yaml, env.lock, metrics.json, report.md}."""

from __future__ import annotations

import json
import platform
import subprocess  # noqa: S404
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from uki.core import runid
from uki.core.runid import make_run_id

REPORTS = (runid.repo_root() or Path.cwd()) / "reports"  # next to the code that produced them, not the cwd
_CODE_DIRS = ("src/", "benchmarks/", "pyproject.toml", "schemas/")


@dataclass(frozen=True)
class Provenance:
    sha: str
    dirty: bool


def code_dirty(porcelain: str) -> bool:
    """True if `git status --porcelain` shows changes in code that affects results (reports/docs ignored)."""
    paths = (
        part.strip().strip('"')
        for line in porcelain.splitlines()
        if len(line) > 3
        for part in line[3:].split(" -> ")  # a rename touches both its source and its destination
    )
    return any(path.startswith(_CODE_DIRS) for path in paths)


def capture() -> Provenance:
    root = runid.repo_root()
    try:
        status = subprocess.run(  # noqa: S603
            ["git", "-C", str(root), "status", "--porcelain"] if root else ["git", "status", "--porcelain"],  # noqa: S607
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        status = ""
    return Provenance(runid.git_sha(), code_dirty(status))


START = capture()  # taken at import = process start: long runs must not be labelled with a later HEAD


def env_lock() -> str:
    try:
        freeze = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        freeze = ""
    if not freeze:  # uv venvs ship without pip; uv itself may be absent from PATH (e.g. under sudo in CI)
        try:
            freeze = subprocess.run(  # noqa: S603
                ["uv", "pip", "freeze", "--python", sys.executable],  # noqa: S607
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            freeze = ""
    return f"# python {platform.python_version()} {platform.machine()} {platform.processor()}\n{freeze}"


def write_run(cfg: dict[str, Any], metrics: dict[str, Any], report_md: str) -> Path:
    run_id = make_run_id(cfg, git_sha=START.sha)
    out = REPORTS / run_id
    rep = 1
    while out.exists():  # a repeat of the same config at the same commit must not overwrite the earlier evidence
        rep += 1
        out = REPORTS / f"{run_id}-r{rep}"
    out.mkdir(parents=True)
    prov = {"start_sha": START.sha, "start_dirty": START.dirty, "end_sha": runid.git_sha()}
    (out / "provenance.json").write_text(json.dumps(prov, sort_keys=True), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=True), encoding="utf-8")
    (out / "env.lock").write_text(env_lock(), encoding="utf-8")
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out / "report.md").write_text(f"# run_id={run_id}\n\n{report_md}", encoding="utf-8")
    return out
