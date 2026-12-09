"""I-5: run_id must name the code that *started* the run, and say whether the tree was dirty."""

import json

from uki.lab import runio


def test_run_id_uses_sha_captured_at_start(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runio, "REPORTS", tmp_path)
    monkeypatch.setattr(runio, "START", runio.Provenance("aaaaaaa1111", dirty=True))
    monkeypatch.setattr("uki.core.runid.git_sha", lambda: "bbbbbbb2222")  # HEAD moved during the run
    out = runio.write_run({"suite": "t"}, {"x": 1}, "md")
    assert "-aaaaaaa-" in out.name
    prov = json.loads((out / "provenance.json").read_text())
    assert prov == {"start_sha": "aaaaaaa1111", "start_dirty": True, "end_sha": "bbbbbbb2222"}


def test_dirty_detection_ignores_reports(monkeypatch) -> None:
    porcelain = "?? reports/20261208-x/\n M docs/ml/GATES.md\n"
    assert runio.code_dirty(porcelain) is False
    assert runio.code_dirty(porcelain + " M src/uki/rag/index.py\n") is True


def test_env_lock_survives_missing_pip_and_uv(monkeypatch) -> None:
    import subprocess

    from uki.lab import runio

    def boom(*a, **k):
        raise FileNotFoundError("no such executable")

    monkeypatch.setattr(subprocess, "run", boom)
    assert runio.env_lock().startswith("# python ")


def test_repeat_run_does_not_overwrite(tmp_path, monkeypatch) -> None:
    from uki.lab import runio

    monkeypatch.setattr(runio, "REPORTS", tmp_path)
    monkeypatch.setattr(runio, "env_lock", lambda: "")
    a = runio.write_run({"x": 1}, {"m": 1}, "first")
    b = runio.write_run({"x": 1}, {"m": 2}, "second")
    assert a != b and b.name == a.name + "-r2"
    assert '"m": 1' in (a / "metrics.json").read_text()


def test_code_dirty_sees_renames_into_code_and_quoted_paths() -> None:
    from uki.lab import runio

    assert runio.code_dirty('R  docs/old.py -> src/uki/new.py\n') is True
    assert runio.code_dirty('R  src/uki/old.py -> docs/old.py\n') is True
    assert runio.code_dirty('?? "src/uki/a b.py"\n') is True
    assert runio.code_dirty('R  docs/a.md -> docs/b.md\n?? "docs/a b.md"\n') is False
