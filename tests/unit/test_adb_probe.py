"""S5: adb probe parsers and profile building on recorded dumpsys output (no phone, no subprocess)."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.fakes import fake_adb
from uki.core.errors import ErrorCode, UkiError
from uki.devices import adb


def _runner(**over: str) -> adb.Runner:
    table = {
        "getprop": fake_adb.GETPROP,
        "cat /proc/meminfo": fake_adb.MEMINFO,
        "df -k /data": fake_adb.DF,
        "dumpsys battery": fake_adb.battery(0),
        "dumpsys thermalservice": fake_adb.thermal(0),
        **over,
    }

    def run(args: Sequence[str]) -> str:
        if list(args) == ["get-state"]:
            return table.get("get-state", "device\n")
        assert args[0] == "shell"
        return table[" ".join(args[1:])]

    return run


# --- parsers ---------------------------------------------------------------------------------------------------------
def test_getprop_parses_bracketed_pairs_and_skips_noise() -> None:
    props = adb.parse_getprop(fake_adb.GETPROP + "garbage line\n[unterminated: [x\n")
    assert props["ro.product.model"] == "SM-A546E"
    assert props["ro.build.version.sdk"] == "34"
    assert "unterminated" not in "".join(props)


def test_battery_tenths_level_scale_and_charger() -> None:
    b = adb.parse_battery(fake_adb.battery(0))
    assert b == {"battery_pct": 80.0, "battery_temp_c": 30.0, "charging": True}


@pytest.mark.parametrize(
    ("text", "charging"),
    [
        ("  AC powered: false\n  USB powered: false\n  status: 3\n", False),  # discharging
        ("  AC powered: false\n  status: 5\n", False),  # stale FULL after unplugging: charger fields win
        ("  status: 5\n", True),  # no charger fields: FULL means on a charger
        ("  status: 3\n", False),
        ("  Wireless powered: true\n", True),
        ("  level: 50\n", None),  # no charger fields at all: unknown, not False
    ],
)
def test_battery_charging_states(text: str, charging: bool | None) -> None:
    assert adb.parse_battery(text)["charging"] is charging


def test_battery_first_block_wins_even_with_spaced_keys() -> None:
    assert adb.parse_battery("  level: 50\n  level : 70\n")["battery_pct"] == 50.0


def test_battery_scale_and_bad_numbers() -> None:
    assert adb.parse_battery("  level: 120\n  scale: 200\n")["battery_pct"] == 60.0
    assert adb.parse_battery("  level: 50\n  scale: 0\n")["battery_pct"] is None
    b = adb.parse_battery("  level: nan\n  temperature: inf\n")
    assert b["battery_pct"] is None and b["battery_temp_c"] is None


def test_thermal_reads_current_hal_section_only() -> None:
    t = adb.parse_thermal(fake_adb.thermal(0))
    assert t["thermal_status"] == "none"
    assert t["temps_c"]["cpu"] == 38.0  # cached 99.0 is outside the current HAL section
    assert t["temps_c"]["skin"] == 31.0  # -273 placeholder dropped
    assert t["temps_c"]["battery"] == 31.2


def test_thermal_section_ends_before_cooling_devices_and_thresholds() -> None:
    # the fake follows the AOSP layout (no blank line between blocks) and puts 120 °C after the section
    assert adb.parse_thermal(fake_adb.thermal(0))["temps_c"]["cpu"] == 38.0


def test_thermal_override_status_is_not_a_measurement() -> None:
    assert adb.parse_thermal("IsStatusOverride: true\nThermal Status: 4\n")["thermal_status"] is None
    assert adb.parse_thermal("IsStatusOverride: false\nThermal Status: 4\n")["thermal_status"] == "critical"


def test_thermal_status_mapping_and_out_of_range() -> None:
    assert adb.parse_thermal("Thermal Status: 3\n")["thermal_status"] == "severe"
    assert adb.parse_thermal("Thermal Status: 7\n")["thermal_status"] is None
    assert adb.parse_thermal("Thermal Status: 1.5\n")["thermal_status"] is None
    assert adb.parse_thermal("")["thermal_status"] is None


def test_thermal_without_hal_header_falls_back_to_all_lines() -> None:
    t = adb.parse_thermal("Temperature{mValue=41.5, mType=0, mName=cpu, mStatus=0}\n")
    assert t["temps_c"] == {"cpu": 41.5}


def test_meminfo_and_df() -> None:
    assert adb.parse_meminfo_gb(fake_adb.MEMINFO) == 7.65
    assert adb.parse_meminfo_gb("MemFree: 1 kB\n") is None
    assert adb.parse_meminfo_gb("MemTotal: x kB\n") is None
    assert adb.parse_df_free_gb(fake_adb.DF) == 53.99
    wrapped = "Filesystem 1K-blocks Used Available Use% Mounted on\n/dev/block/very-long-name\n  9000000 4000000 5000000 44% /data\n"
    assert adb.parse_df_free_gb(wrapped) == 5.12  # 5e6 KiB on the wrapped second line
    assert adb.parse_df_free_gb("Filesystem 1K-blocks Used Available\n") is None
    assert adb.parse_df_free_gb("/data: Permission denied\n") is None


def test_device_slug_is_a_valid_device_id() -> None:
    assert adb.device_slug({"ro.product.manufacturer": "Xiaomi", "ro.product.model": "Redmi Note 13 Pro+"}) == (
        "adb-xiaomi-redmi-note-13-pro"
    )
    assert adb.device_slug({}) == "adb-android"
    assert len(adb.device_slug({"ro.product.model": "x" * 200})) <= 64


# --- profile and trace -----------------------------------------------------------------------------------------------
def test_probe_profile_is_measured_with_null_speeds() -> None:
    p = adb.probe_profile(_runner())
    assert p.source == "measured"
    assert p.device_id == "adb-samsung-sm-a546e"
    assert (p.os.name, p.os.version) == ("android", "14")
    assert p.memory.ram_gb == 7.65 and p.memory.process_budget_gb is None
    assert p.storage.free_gb == 53.99
    assert p.thermal.api == "android_thermal_status" and p.thermal.headroom_api is True
    assert p.power.charge_detect is True and p.power.idle_detect is True
    assert p.backends == ()
    assert dict(p.measured.train_tps) == {} and p.measured.sustained_ratio_6h is None  # I-7
    assert p.measured.background_gpu is None


def test_probe_profile_old_phone_without_thermal_service() -> None:
    old = "[ro.build.version.release]: [8.1]\n[ro.build.version.sdk]: [27]\n[ro.product.model]: [X]\n"
    p = adb.probe_profile(_runner(getprop=old, **{"dumpsys thermalservice": "Can't find service: thermalservice\n"}))
    assert p.thermal.api == "none" and p.thermal.headroom_api is False
    assert p.os.version == "8.1"


def test_probe_profile_headroom_needs_sdk_30() -> None:
    props = adb.parse_getprop(fake_adb.GETPROP.replace("[34]", "[29]"))
    p = adb.probe_profile(_runner(), props=props)
    assert p.thermal.api == "android_thermal_status" and p.thermal.headroom_api is False


def test_probe_profile_unreadable_meminfo_is_parse_failed() -> None:
    with pytest.raises(UkiError) as e:
        adb.probe_profile(_runner(**{"cat /proc/meminfo": "permission denied"}))
    assert e.value.code is ErrorCode.E_PARSE_FAILED


def test_probe_profile_explicit_device_id_and_missing_release() -> None:
    p = adb.probe_profile(_runner(getprop="[ro.build.version.sdk]: [22]\n"), device_id="my-phone")
    assert p.device_id == "my-phone" and p.os.version == "unknown" and p.power.idle_detect is False


@pytest.mark.parametrize("getprop", ["", "[ro.build.version.sdk]: [abc]\n"])
def test_probe_profile_without_sdk_level_fails_instead_of_guessing(getprop: str) -> None:
    with pytest.raises(UkiError) as e:
        adb.probe_profile(_runner(getprop=getprop))
    assert e.value.code is ErrorCode.E_PARSE_FAILED and e.value.detail_counts == {"sdk": 0}


def test_optional_commands_survive_a_failing_exit_required_ones_do_not() -> None:
    def run(args: Sequence[str]) -> str:
        if args[1:] in (["dumpsys", "thermalservice"], ["df", "-k", "/data"], ["dumpsys", "battery"]):
            raise adb.CommandFailed(ErrorCode.E_BACKEND_ERROR, {"returncode": 1})
        return _runner()(args)

    p = adb.probe_profile(run)
    assert p.thermal.api == "none" and p.storage.free_gb is None and p.power.charge_detect is False
    s = adb.sample(run, 0.0)
    assert (s.battery_pct, s.thermal_status) == (None, None)

    def lost(args: Sequence[str]) -> str:
        raise UkiError(ErrorCode.E_BACKEND_ERROR, {"timeout_s": 30.0})

    with pytest.raises(UkiError):
        adb.optional_shell(lost, "dumpsys", "battery")


def test_ensure_device_rejects_unauthorized() -> None:
    adb.ensure_device(_runner())
    with pytest.raises(UkiError) as e:
        adb.ensure_device(_runner(**{"get-state": "unauthorized\n"}))
    assert e.value.code is ErrorCode.E_COMPANION_UNREACHABLE


def test_trace_keeps_a_fixed_grid_when_adb_is_slow() -> None:
    now = [0.0]
    waits: list[float] = []

    def clock() -> float:
        return now[0]

    def slow(args: Sequence[str]) -> str:
        now[0] += 0.4  # every adb call costs 0.4 s
        return _runner()(args)

    def sleep(s: float) -> None:
        waits.append(s)
        now[0] += s

    samples = adb.trace(slow, 3, 2.0, clock=clock, sleep=sleep)
    assert [s.t_s for s in samples] == [0.0, 2.0, 4.0]
    assert waits == pytest.approx([1.2, 1.2])  # 2.0 minus the two calls of one sample


def test_trace_never_sleeps_negative_when_adb_overruns() -> None:
    now = [0.0]
    waits: list[float] = []

    def slow(args: Sequence[str]) -> str:
        now[0] += 5.0
        return _runner()(args)

    adb.trace(slow, 2, 1.0, clock=lambda: now[0], sleep=waits.append)
    assert waits == [0.0]


@pytest.mark.parametrize(("n", "interval"), [(0, 1.0), (2, -1.0), (2, float("nan"))])
def test_trace_rejects_bad_arguments(n: int, interval: float) -> None:
    with pytest.raises(ValueError):
        adb.trace(_runner(), n, interval)


def test_summarize_series_worst_status_and_charging_share() -> None:
    mk = adb.Sample
    samples = [mk(0.0, 80.0, 30.0, True, "none", 38.0, 31.0), mk(30.0, 79.0, 31.5, False, "moderate", 41.0, None),
               mk(60.0, 78.0, 32.0, True, "light", 40.0, 32.0)]  # fmt: skip
    s = adb.summarize(samples)
    assert s["n"] == 3 and s["duration_s"] == 60.0
    assert s["battery_temp_c"] == {"min": 30.0, "median": 31.5, "max": 32.0, "delta": 2.0}
    assert s["battery_pct"]["delta"] == -2.0
    assert s["skin_temp_c"]["median"] == 31.5
    assert s["worst_thermal_status"] == "moderate"
    assert s["charging_share"] == pytest.approx(0.6667)


def test_summarize_empty_and_unreported() -> None:
    s = adb.summarize([adb.Sample(0.0, None, None, None, None, None, None)])
    assert s["battery_pct"] is None and s["worst_thermal_status"] is None and s["charging_share"] is None
    assert adb.summarize([])["duration_s"] == 0.0


# --- robustness: no text crashes a parser ----------------------------------------------------------------------------
@settings(max_examples=300, deadline=None)
@given(st.text(max_size=400))
def test_parsers_never_raise_on_arbitrary_text(text: str) -> None:
    adb.parse_getprop(text)
    b = adb.parse_battery(text)
    assert b["battery_pct"] is None or isinstance(b["battery_pct"], float)
    t = adb.parse_thermal(text)
    assert t["thermal_status"] in (None, *adb.THERMAL_STATUS)
    assert all(-40.0 < v < 150.0 for v in t["temps_c"].values())
    adb.parse_meminfo_gb(text)
    adb.parse_df_free_gb(text)


@settings(max_examples=200, deadline=None)
@given(st.dictionaries(st.sampled_from(["ro.product.manufacturer", "ro.product.model"]), st.text(max_size=120)))
def test_device_slug_always_matches_profile_pattern(props: dict[str, str]) -> None:
    import re

    assert re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", adb.device_slug(props))
