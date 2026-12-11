"""[LAB] Run a child process under a hard memory budget (cgroup v1): the RAM of the phone the emulator stands in for.

A child that touches more than the limit is killed by the kernel, exactly as Android kills an app. Where the memory
hierarchy is not writable (CI, macOS, cgroup v2 without delegation) `cgroup_available()` is False and callers must
report NOT MEASURED instead of inventing a number.
"""

from __future__ import annotations

import itertools
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path("/sys/fs/cgroup/memory")
MIN_LIMIT = 16 * 1024 * 1024
_COUNTER = itertools.count()


@dataclass(frozen=True)
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    oom_killed: bool
    peak_bytes: int | None  # cgroup high-water mark (anonymous memory plus page cache of the child)
    limit_bytes: int


def cgroup_available() -> bool:
    probe = ROOT / f"uki-emu-probe-{os.getpid()}"
    try:
        probe.mkdir()
    except OSError:
        return False
    try:
        (probe / "memory.limit_in_bytes").write_text(str(1 << 30))
        return True
    except OSError:
        return False
    finally:
        probe.rmdir()


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _oom_kills(group: Path) -> int:
    try:
        for line in (group / "memory.oom_control").read_text().splitlines():
            if line.startswith("oom_kill "):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def run_limited(argv: Sequence[str], limit_bytes: int, *, env: Mapping[str, str] | None = None,
                cwd: str | os.PathLike[str] | None = None, timeout_s: float | None = None) -> RunResult:  # fmt: skip
    """Run `argv` with at most `limit_bytes` of memory; `oom_killed` is True only when the kernel killed it for that."""
    if limit_bytes < MIN_LIMIT:
        raise ValueError("limit_bytes is below 16 MiB: nothing can start")
    group = ROOT / f"uki-emu-{os.getpid()}-{next(_COUNTER)}"
    group.mkdir()
    try:
        (group / "memory.limit_in_bytes").write_text(str(limit_bytes))
        swap = group / "memory.memsw.limit_in_bytes"
        if swap.exists():
            swap.write_text(str(limit_bytes))  # no swap: the budget is the budget

        def join() -> None:
            (group / "cgroup.procs").write_text(str(os.getpid()))

        proc = subprocess.run(  # noqa: S603 - argv is built by our own benchmark, never from user input
            list(argv), capture_output=True, text=True, env=dict(env) if env else None, cwd=cwd, timeout=timeout_s,
            preexec_fn=join, check=False,  # noqa: PLW1509 - the child must join the group before it allocates
        )
        peak = _read_int(group / "memory.max_usage_in_bytes")
        failed = (_read_int(group / "memory.failcnt") or 0) > 0 or _oom_kills(group) > 0
        return RunResult(proc.returncode, proc.stdout, proc.stderr, proc.returncode == -9 and failed, peak, limit_bytes)
    finally:
        group.rmdir()
