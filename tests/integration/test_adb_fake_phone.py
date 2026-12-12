"""S5: the real subprocess path and the probe script end to end, against a fake `adb` executable (no phone)."""

from __future__ import annotations

import json
import os
import runpy
import stat
import sys
from pathlib import Path

import pytest
import yaml

from uki.core.errors import ErrorCode, UkiError
from uki.devices import adb
from uki.devices.profile import load_profile
from uki.lab import runio

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "tests" / "fakes" / "fake_adb.py"
SERIAL = "R58W12ABCDE"  # the fake's ro.serialno: must never reach a report


@pytest.fixture
def fake_adb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    exe = tmp_path / "bin" / "adb"
    exe.parent.mkdir()
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n', "utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_ADB_COUNTER", str(tmp_path / "calls"))
    monkeypatch.setenv("FAKE_ADB_LOG", str(tmp_path / "argv.log"))
    for k in ("FAKE_ADB_STATE", "FAKE_ADB_GARBAGE", "FAKE_ADB_NO_THERMAL"):
        monkeypatch.delenv(k, raising=False)
    return exe


def test_subprocess_runner_probe_and_heating_trace(fake_adb: Path) -> None:
    run = adb.subprocess_runner("adb")
    adb.ensure_device(run)
    p = adb.probe_profile(run)
    assert p.device_id == "adb-samsung-sm-a546e" and p.memory.ram_gb == 7.65
    samples = adb.trace(run, 6, 0.0)
    temps = [s.battery_temp_c for s in samples]
    assert temps == sorted(temps) and temps[-1] > temps[0]  # the fake phone warms on every sample
    s = adb.summarize(samples)
    assert s["worst_thermal_status"] == "light" and s["charging_share"] == 1.0


def test_serial_is_passed_with_dash_s(fake_adb: Path, tmp_path: Path) -> None:
    adb.ensure_device(adb.subprocess_runner("adb", serial="emulator-5554"))
    assert (tmp_path / "argv.log").read_text().splitlines() == ["-s emulator-5554 get-state"]


@pytest.mark.parametrize("state", ["unauthorized", "offline"])
def test_unready_phone_is_unreachable(fake_adb: Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    monkeypatch.setenv("FAKE_ADB_STATE", state)
    run = adb.subprocess_runner("adb")
    with pytest.raises(UkiError) as e:
        adb.ensure_device(run)
    assert e.value.code is ErrorCode.E_COMPANION_UNREACHABLE
    with pytest.raises(UkiError) as e2:
        adb.read_props(run)
    assert e2.value.code is ErrorCode.E_BACKEND_ERROR and "returncode" in e2.value.detail_counts


def test_no_device_is_backend_error_without_stderr(fake_adb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_ADB_STATE", "missing")
    with pytest.raises(UkiError) as e:
        adb.ensure_device(adb.subprocess_runner("adb"))
    assert e.value.code is ErrorCode.E_BACKEND_ERROR and "devices" not in str(e.value)


def test_missing_adb_binary() -> None:
    with pytest.raises(UkiError) as e:
        adb.subprocess_runner("adb-does-not-exist-xyz")
    assert e.value.code is ErrorCode.E_BACKEND_ERROR and e.value.detail_counts["adb_found"] == 0


def test_timeout_is_backend_error(tmp_path: Path) -> None:
    hang = tmp_path / "adb-hang"
    hang.write_text("#!/bin/sh\nsleep 5\n", "utf-8")
    hang.chmod(0o755)
    with pytest.raises(UkiError) as e:
        adb.subprocess_runner(str(hang), timeout_s=0.2)(["get-state"])
    assert e.value.code is ErrorCode.E_BACKEND_ERROR and e.value.detail_counts["timeout_s"] == 0.2


def test_phone_without_thermal_service_still_probes(fake_adb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_ADB_NO_THERMAL", "1")
    run = adb.subprocess_runner("adb")
    p = adb.probe_profile(run)
    assert p.thermal.api == "none" and p.thermal.headroom_api is False and p.memory.ram_gb == 7.65
    s = adb.sample(run, 0.0)
    assert s.thermal_status is None and s.battery_temp_c is not None


def test_garbage_output_fails_closed(fake_adb: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_ADB_GARBAGE", "1")
    run = adb.subprocess_runner("adb")
    with pytest.raises(UkiError) as e:
        adb.probe_profile(run)
    assert e.value.code is ErrorCode.E_PARSE_FAILED
    s = adb.sample(run, 0.0)
    assert (s.battery_pct, s.thermal_status, s.charging) == (None, None, None)


def _run_script(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(sys, "argv", [str(ROOT / "benchmarks" / "s5_adb_probe.py"), *argv])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "benchmarks" / "s5_adb_probe.py"), run_name="__main__")
    return int(e.value.code or 0)


def test_script_writes_report_profile_and_no_serial(fake_adb: Path, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:  # fmt: skip
    monkeypatch.setattr(runio, "REPORTS", tmp_path / "reports")
    prof_path = tmp_path / "measured.yaml"
    code = _run_script(["--minutes", "0.05", "--interval", "1", "--serial", SERIAL, "--save-profile", str(prof_path)],
                       monkeypatch)  # fmt: skip
    assert code == 0
    (run_dir,) = (tmp_path / "reports").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["profile"]["source"] == "measured" and metrics["summary"]["n"] == 4
    assert metrics["device"]["ro.product.model"] == "SM-A546E"
    report = (run_dir / "report.md").read_text()
    assert "not evidence for Gate 2" in report and "SM-A546E" in report
    assert "on a charger (USB counts) in 100% of samples" in report  # the fake reports USB powered
    for f in run_dir.iterdir():
        assert SERIAL not in f.read_text(errors="replace"), f.name  # the serial identifies one phone
    assert SERIAL not in prof_path.read_text()
    profile = load_profile(prof_path)
    assert profile.source == "measured" and profile.measured.sustained_ratio_6h is None
    assert yaml.safe_load(prof_path.read_text())["device_id"] == "adb-samsung-sm-a546e"


def test_script_exits_2_with_a_hint_when_phone_unauthorized(fake_adb: Path, monkeypatch: pytest.MonkeyPatch,
                                                            capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    monkeypatch.setenv("FAKE_ADB_STATE", "unauthorized")
    assert _run_script(["--minutes", "0"], monkeypatch) == 2
    err = capsys.readouterr().err
    assert "E_COMPANION_UNREACHABLE" in err and "USB debugging" in err


def test_script_rejects_bad_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run_script(["--interval", "0"], monkeypatch) == 2


def test_cli_registers_suite_outside_all() -> None:
    from uki import cli

    assert (cli.ROOT / "benchmarks" / cli.SUITES["s5-adb-probe"]).is_file()
    assert "s5-adb-probe" not in cli.ALL  # needs a phone on adb
