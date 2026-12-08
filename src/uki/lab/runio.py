"""Write reproducible run artifacts: reports/<run_id>/{config.yaml, env.lock, metrics.json, report.md}."""

from __future__ import annotations

import json
import platform
import subprocess  # noqa: S404
import sys
from pathlib import Path
from typing import Any

import yaml

from uki.core.runid import make_run_id

REPORTS = Path("reports")


def env_lock() -> str:
    try:
        freeze = subprocess.run(  # noqa: S603
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=False, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        freeze = ""
    if not freeze:
        freeze = subprocess.run(  # noqa: S603
            ["uv", "pip", "freeze", "--python", sys.executable],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=60,  # noqa: S607
        ).stdout
    return f"# python {platform.python_version()} {platform.machine()} {platform.processor()}\n{freeze}"


def write_run(cfg: dict[str, Any], metrics: dict[str, Any], report_md: str) -> Path:
    run_id = make_run_id(cfg)
    out = REPORTS / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=True), encoding="utf-8")
    (out / "env.lock").write_text(env_lock(), encoding="utf-8")
    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (out / "report.md").write_text(f"# run_id={run_id}\n\n{report_md}", encoding="utf-8")
    return out
