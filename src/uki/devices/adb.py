"""Read a real Android phone over adb: hardware facts for a measured DeviceProfile and a battery/thermal trace.

Everything goes through a `Runner` (argv after `adb [-s SERIAL]` -> stdout), so the parsers are tested on recorded
dumpsys output and the subprocess path on a fake `adb` executable; no phone is needed in CI.

What this measures: OS version and SDK level, MemTotal, free space on /data, the OS thermal status and HAL
temperatures, battery level, temperature and charger state. What it does NOT measure: training speed, sustained
ratio, process memory budget, GPU in background. Those stay null in the profile (I-7), so a probed profile is
`source: measured` for its hardware facts only, and no trace from here is evidence for Gate 2 (no training load ran).
The adb serial is never stored: it identifies one physical phone.
"""

from __future__ import annotations

import math
import re
import shutil
import statistics
import subprocess  # noqa: S404 - adb is the documented transport to the phone
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from uki.core.errors import ErrorCode, UkiError
from uki.devices.profile import DeviceProfile, parse_profile

Runner = Callable[[Sequence[str]], str]

# android.os.PowerManager THERMAL_STATUS_* (API 29); the same closed set the soak log accepts
THERMAL_STATUS = ("none", "light", "moderate", "severe", "critical", "emergency", "shutdown")
# android.hardware.thermal Temperature types worth tracing
TEMP_TYPES = {0: "cpu", 1: "gpu", 2: "battery", 3: "skin"}
HEADROOM_SDK = 30  # PowerManager.getThermalHeadroom
DOZE_SDK = 23  # device idle (Doze) and JobScheduler idle constraint
MAX_OUTPUT = 1 << 20  # a dumpsys section is a few KB; longer output is cut before decoding and parsing
_GETPROP = re.compile(r"^\[([^\]]+)\]: \[(.*)\]$")
_HAL_TEMP = re.compile(r"Temperature\{mValue=(-?[\d.]+), mType=(-?\d+), mName=([^,]+), mStatus=(-?\d+)\}")
_SLUG = re.compile(r"[^a-z0-9._-]+")


@dataclass(frozen=True)
class Sample:
    t_s: float
    battery_pct: float | None
    battery_temp_c: float | None
    charging: bool | None
    thermal_status: str | None
    cpu_temp_c: float | None
    skin_temp_c: float | None


class CommandFailed(UkiError):
    """adb itself answered, but the command on the phone exited non-zero (e.g. a dumpsys service an old phone lacks)."""


def subprocess_runner(adb: str = "adb", serial: str | None = None, timeout_s: float = 30.0) -> Runner:
    """A Runner over the real adb binary. A missing binary, no device, an unauthorized device or a timeout is
    E_BACKEND_ERROR with numeric details only (adb's stderr can carry the serial)."""
    exe = shutil.which(adb)
    if exe is None:
        raise UkiError(ErrorCode.E_BACKEND_ERROR, {"adb_found": 0})
    prefix = [exe, *(["-s", serial] if serial else [])]

    def run(args: Sequence[str]) -> str:
        try:
            r = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [*prefix, *args], capture_output=True, timeout=timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            raise UkiError(ErrorCode.E_BACKEND_ERROR, {"timeout_s": float(timeout_s)}) from None
        if r.returncode != 0:
            raise CommandFailed(ErrorCode.E_BACKEND_ERROR, {"returncode": r.returncode})
        return r.stdout[:MAX_OUTPUT].decode("utf-8", errors="replace")

    return run


def shell(run: Runner, *cmd: str) -> str:
    return run(["shell", *cmd])


def optional_shell(run: Runner, *cmd: str) -> str:
    """A fact the profile can do without: a failing command reads as no output, so its parser reports null.
    A lost phone (timeout, adb gone) still raises."""
    try:
        return shell(run, *cmd)
    except CommandFailed:
        return ""


def ensure_device(run: Runner) -> None:
    """`adb get-state` prints `device` only for a connected, authorized phone."""
    state = run(["get-state"]).strip()
    if state != "device":
        raise UkiError(ErrorCode.E_COMPANION_UNREACHABLE, {"state_ok": 0})


# --- parsers (pure) --------------------------------------------------------------------------------------------------
def parse_getprop(text: str) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in text.splitlines():
        m = _GETPROP.match(line.strip())
        if m:
            props[m.group(1)] = m.group(2)
    return props


def _kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.strip().partition(":")
        key = key.strip()
        if sep and key and key not in out:  # the first block wins (later ones are history/overrides)
            out[key] = value.strip()
    return out


def _num(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_battery(text: str) -> dict[str, Any]:
    """`dumpsys battery`: level/scale -> pct, temperature in tenths of a degree, any charger or status 2/5 = charging."""
    kv = _kv(text)
    level, scale = _num(kv.get("level")), _num(kv.get("scale", "100"))
    pct = None if level is None or scale is None or scale <= 0 else round(100.0 * level / scale, 3)
    tenths = _num(kv.get("temperature"))
    temp = None if tenths is None else round(tenths / 10.0, 3)
    plugged = [kv[k] for k in ("AC powered", "USB powered", "Wireless powered", "Dock powered") if k in kv]
    status = _num(kv.get("status"))
    charging: bool | None
    if plugged:  # the charger fields are the truth: some phones keep `status: 5` (FULL) for a while after unplugging
        charging = any(p == "true" for p in plugged)
    elif status is not None:
        charging = status in (2.0, 5.0)  # BATTERY_STATUS_CHARGING / _FULL
    else:
        charging = None
    return {"battery_pct": pct, "battery_temp_c": temp, "charging": charging}


def parse_thermal(text: str) -> dict[str, Any]:
    """`dumpsys thermalservice`: the OS thermal status and the max current HAL temperature per type.

    A status forced with `cmd thermalservice override-status` (IsStatusOverride: true) is not a measurement: null.
    Temperatures come from the indented lines under "Current temperatures from HAL:" only (the cached block above
    and the cooling devices / thresholds below are other things); with no such header, from every line."""
    kv = _kv(text)
    status_num = _num(kv.get("Thermal Status"))
    status = None
    if status_num is not None and status_num.is_integer() and 0 <= status_num < len(THERMAL_STATUS):
        status = THERMAL_STATUS[int(status_num)]
    if kv.get("IsStatusOverride", "").lower() == "true":
        status = None
    hal = text.split("Current temperatures from HAL:", 1)
    if len(hal) == 2:
        lines = hal[1].split("\n")[1:]
        end = next((i for i, ln in enumerate(lines) if ln.strip() and not ln[:1].isspace()), len(lines))
        section = "\n".join(lines[:end])
    else:
        section = text
    temps: dict[str, float] = {}
    for m in _HAL_TEMP.finditer(section):
        value, kind = _num(m.group(1)), TEMP_TYPES.get(int(m.group(2)))
        if value is not None and kind is not None and -40.0 < value < 150.0:  # outside = a sensor placeholder
            temps[kind] = max(temps.get(kind, -math.inf), value)
    return {"thermal_status": status, "temps_c": temps}


def parse_meminfo_gb(text: str) -> float | None:
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            kb = _num(parts[1]) if len(parts) >= 2 else None
            return None if kb is None or kb <= 0 else round(kb * 1024 / 1e9, 2)
    return None


def parse_df_free_gb(text: str) -> float | None:
    """`df -k /data`: the Available column of the last data row (toybox wraps long device names onto two lines)."""
    rows = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("Filesystem")]
    if not rows:
        return None
    cells = rows[-1]
    nums = [c for c in cells if c.isdigit()]
    if len(nums) < 3:  # 1K-blocks, Used, Available
        return None
    return round(int(nums[2]) * 1024 / 1e9, 2)


def device_slug(props: Mapping[str, str]) -> str:
    raw = f"{props.get('ro.product.manufacturer', '')}-{props.get('ro.product.model', '')}".lower()
    slug = _SLUG.sub("-", raw).strip("-._")[:56]
    return f"adb-{slug}" if slug else "adb-android"


# --- probes over a Runner --------------------------------------------------------------------------------------------
def read_props(run: Runner) -> dict[str, str]:
    return parse_getprop(shell(run, "getprop"))


def probe_profile(run: Runner, device_id: str | None = None, props: Mapping[str, str] | None = None) -> DeviceProfile:
    props = dict(props) if props is not None else read_props(run)
    sdk_raw = props.get("ro.build.version.sdk", "")
    if not sdk_raw.isdigit():  # the profile's API flags are booleans: without the SDK level they would be guesses
        raise UkiError(ErrorCode.E_PARSE_FAILED, {"sdk": 0})
    sdk = int(sdk_raw)
    ram = parse_meminfo_gb(shell(run, "cat", "/proc/meminfo"))
    if ram is None:
        raise UkiError(ErrorCode.E_PARSE_FAILED, {"meminfo": 0})
    thermal = parse_thermal(optional_shell(run, "dumpsys", "thermalservice"))
    battery = parse_battery(optional_shell(run, "dumpsys", "battery"))
    has_status = thermal["thermal_status"] is not None
    return parse_profile({
        "device_id": device_id or device_slug(props),
        "source": "measured",
        "os": {"name": "android", "version": (props.get("ro.build.version.release") or "unknown")[:32]},
        "memory": {"ram_gb": ram, "process_budget_gb": None},  # MemTotal, not the marketed size; budget not measured
        "storage": {"free_gb": parse_df_free_gb(optional_shell(run, "df", "-k", "/data"))},
        "thermal": {"api": "android_thermal_status" if has_status else "none",
                    "headroom_api": has_status and sdk >= HEADROOM_SDK},
        "power": {"charge_detect": battery["charging"] is not None, "idle_detect": sdk >= DOZE_SDK},
        "backends": [],  # no backend was run on this phone
        "measured": {"train_tps": {}, "sustained_ratio_6h": None, "background_gpu": None},
    })  # fmt: skip


def sample(run: Runner, t_s: float) -> Sample:
    b = parse_battery(optional_shell(run, "dumpsys", "battery"))
    th = parse_thermal(optional_shell(run, "dumpsys", "thermalservice"))
    temps: dict[str, float] = th["temps_c"]
    return Sample(t_s=round(t_s, 3), battery_pct=b["battery_pct"], battery_temp_c=b["battery_temp_c"],
                  charging=b["charging"], thermal_status=th["thermal_status"],
                  cpu_temp_c=temps.get("cpu"), skin_temp_c=temps.get("skin"))  # fmt: skip


def trace(run: Runner, n: int, interval_s: float, *, clock: Callable[[], float] = time.monotonic,
          sleep: Callable[[float], None] = time.sleep) -> list[Sample]:  # fmt: skip
    """n samples, one every interval_s on the clock (a slow adb call shortens the next wait, never shifts the grid)."""
    if n < 1 or not math.isfinite(interval_s) or interval_s < 0:
        raise ValueError("trace needs n >= 1 and a finite interval >= 0")
    t0 = clock()
    out: list[Sample] = []
    for i in range(n):
        out.append(sample(run, clock() - t0))
        if i + 1 < n:
            sleep(max(0.0, t0 + (i + 1) * interval_s - clock()))
    return out


def summarize(samples: Sequence[Sample]) -> dict[str, Any]:
    def series(name: str) -> list[float]:
        return [v for s in samples if isinstance(v := getattr(s, name), float)]

    def stats(xs: list[float]) -> dict[str, float] | None:
        if not xs:
            return None
        return {"min": min(xs), "median": round(statistics.median(xs), 3), "max": max(xs),
                "delta": round(xs[-1] - xs[0], 3)}  # fmt: skip

    statuses = [s.thermal_status for s in samples if s.thermal_status is not None]
    worst = max(statuses, key=THERMAL_STATUS.index) if statuses else None
    charging = [s.charging for s in samples if s.charging is not None]
    return {
        "n": len(samples),
        "duration_s": samples[-1].t_s - samples[0].t_s if samples else 0.0,
        "battery_pct": stats(series("battery_pct")),
        "battery_temp_c": stats(series("battery_temp_c")),
        "cpu_temp_c": stats(series("cpu_temp_c")),
        "skin_temp_c": stats(series("skin_temp_c")),
        "worst_thermal_status": worst,
        "charging_share": round(sum(charging) / len(charging), 4) if charging else None,
    }


def samples_as_dicts(samples: Sequence[Sample]) -> list[dict[str, Any]]:
    return [asdict(s) for s in samples]
