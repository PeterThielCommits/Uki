"""Memory-limited child runs (cgroup v1): the phone emulator's hard RAM budget. Skipped where cgroups are not writable.

Evals S3-mvp.md C83."""

from __future__ import annotations

import sys

import pytest

from uki.lab.cgroup import cgroup_available, run_limited

pytestmark = pytest.mark.skipif(not cgroup_available(), reason="memory cgroup v1 is not writable here")

MB = 1024 * 1024


def test_a_small_child_runs_and_its_peak_is_reported() -> None:
    r = run_limited([sys.executable, "-c", "print('ok')"], limit_bytes=512 * MB)
    assert r.returncode == 0 and r.stdout.strip() == "ok" and not r.oom_killed
    assert r.peak_bytes is not None and 0 < r.peak_bytes < 512 * MB


def test_a_child_that_touches_more_than_the_budget_is_killed_and_flagged() -> None:
    code = "b = bytearray(600 * 1024 * 1024); b[::4096] = b'1' * len(b[::4096]); print('survived')"
    r = run_limited([sys.executable, "-c", code], limit_bytes=200 * MB)
    assert r.oom_killed and r.returncode != 0 and "survived" not in r.stdout


def test_an_ordinary_failure_is_not_reported_as_oom() -> None:
    r = run_limited([sys.executable, "-c", "raise SystemExit(3)"], limit_bytes=512 * MB)
    assert r.returncode == 3 and not r.oom_killed


def test_the_limit_must_be_sane_and_the_group_is_removed() -> None:
    with pytest.raises(ValueError):
        run_limited([sys.executable, "-c", "pass"], limit_bytes=1024)
    from pathlib import Path

    assert not list(Path("/sys/fs/cgroup/memory").glob("uki-emu-*"))
