"""Review 4: run provenance must not depend on the caller's working directory."""

import os
import subprocess
from pathlib import Path

import pytest

from uki.core import runid

ROOT = Path(runid.__file__).resolve().parents[3]
# These tests compare against the checkout's own HEAD; from an archive (sdist, tarball) there is none to compare.
pytestmark = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs a git checkout")


def _repo_head() -> str:
    root = ROOT
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()  # fmt: skip


def test_git_sha_is_the_checkout_of_this_code_not_the_cwd_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = tmp_path / "other"
    other.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}  # fmt: skip
    for cmd in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
        subprocess.run(["git", "-C", str(other), *cmd], check=True, env=env)
    monkeypatch.chdir(other)
    assert runid.git_sha() == _repo_head()
    assert runid.git_sha() != subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                             check=True).stdout.strip()  # fmt: skip


def test_runio_dirty_flag_and_reports_dir_are_anchored_to_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from uki.lab import runio

    monkeypatch.chdir(tmp_path)
    assert runio.REPORTS.is_absolute()
    assert (runio.REPORTS.parent / "pyproject.toml").is_file()
    assert runio.capture().sha == _repo_head()
