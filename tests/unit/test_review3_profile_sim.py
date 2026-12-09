"""Review 3: load_profile reports every unreadable file as E_SCHEMA_INVALID (no YAML snippet, no other exception type)
and caps the read; a simulated soak night that ends within one sample is still a valid two-sample log."""

from __future__ import annotations

from pathlib import Path

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.devices.profile import MAX_PROFILE_BYTES, load_profile
from uki.eval.gate2 import analyze_night, load_criteria
from uki.runtime.sim import DT_S, ThermalModel, simulate_soak
from uki.runtime.soaklog import DeviceKey, SecretKey, verify
from uki.runtime.thermal import IOS

VALID = """device_id: abc
source: simulated
os: {name: ios, version: "17"}
memory: {ram_gb: 4.0}
storage: {}
thermal: {api: none}
power: {charge_detect: true, idle_detect: true}
backends: []
measured: {}
"""


@pytest.mark.parametrize(
    "body", ["device_id: [unclosed\n", "a:\n\tb: 1\n", b"\xff\xfe", "- 1\n- 2\n", "device_id: abc\n" + "x" * 10]
)
def test_unreadable_profile_is_schema_invalid(tmp_path: Path, body: str | bytes) -> None:
    p = tmp_path / "p.yaml"
    if isinstance(body, bytes):
        p.write_bytes(body)
    else:
        p.write_text(body)
    with pytest.raises(UkiError) as e:
        load_profile(p)
    assert e.value.code is ErrorCode.E_SCHEMA_INVALID
    assert e.value.__cause__ is None and (e.value.__context__ is None or e.value.__suppress_context__)


def test_oversized_profile_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "p.yaml"
    p.write_text(VALID + "#" * (MAX_PROFILE_BYTES + 1))
    with pytest.raises(UkiError):
        load_profile(p)


def test_valid_profile_still_loads(tmp_path: Path) -> None:
    p = tmp_path / "p.yaml"
    p.write_text(VALID)
    assert load_profile(p).device_id == "abc"


@pytest.mark.parametrize("planned", [1, 200, 300])
def test_short_simulated_night_is_a_valid_signed_log(planned: int) -> None:
    key = b"k" * 32
    keys = {"k1": DeviceKey("d1", SecretKey(key))}
    log = simulate_soak(IOS, ThermalModel(), device_id="d1", os_name="ios", night_index=0, planned_tokens=planned,
                        tps=10.0, key_id="k1", key=key)  # fmt: skip
    samples = log["samples"]
    assert len(samples) == 2 and verify(log, keys)
    assert log["outcome"]["completed"] is True and log["outcome"]["tokens_trained"] == 300  # one 30 s step
    assert samples[-1]["duty"] == 0.0 and samples[-1]["tokens_per_s"] == 0.0  # idle closing interval
    assert log["outcome"]["duration_min"] * 60 == samples[-1]["t_s"] + DT_S  # analyzer: last sample = one cadence
    r = analyze_night(log, load_criteria(Path("configs/gate2_criteria.yaml")), keys, True)
    assert "log_incomplete" not in r.failures and "unsigned_or_tampered" not in r.failures


def test_long_simulated_night_keeps_one_sample_per_interval() -> None:
    log = simulate_soak(IOS, ThermalModel(), device_id="d1", os_name="ios", night_index=0, planned_tokens=10_000,
                        tps=10.0, key_id="k1", key=b"k" * 32)  # fmt: skip
    ts = [s["t_s"] for s in log["samples"]]
    assert ts == [i * DT_S for i in range(len(ts))]
