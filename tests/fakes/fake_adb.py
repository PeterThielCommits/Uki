"""A stand-in `adb` for tests: answers the commands uki.devices.adb sends with recorded-format output.

Environment:
  FAKE_ADB_STATE   device (default) | unauthorized | offline | missing (exit 1, like adb with no device)
  FAKE_ADB_COUNTER file whose number of lines counts `dumpsys battery` calls; each call warms the phone by 0.5 °C
  FAKE_ADB_GARBAGE 1 = every shell command prints noise instead of its normal output
  FAKE_ADB_LOG     file that gets one line per argv (to assert what was sent, e.g. that -s SERIAL was used)
  FAKE_ADB_NO_THERMAL 1 = `dumpsys thermalservice` exits 1 like a phone without the service
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

GETPROP = """[ro.build.version.release]: [14]
[ro.build.version.sdk]: [34]
[ro.product.manufacturer]: [samsung]
[ro.product.model]: [SM-A546E]
[ro.product.cpu.abi]: [arm64-v8a]
[ro.soc.manufacturer]: [Samsung]
[ro.soc.model]: [s5e8835]
[ro.serialno]: [R58W12ABCDE]
"""
MEMINFO = "MemTotal:        7468468 kB\nMemFree:          312004 kB\nMemAvailable:    2803416 kB\n"
DF = "Filesystem       1K-blocks     Used Available Use% Mounted on\n/dev/block/dm-50 114085548 61234560  52720988  54% /data\n"


def battery(calls: int) -> str:
    temp = 300 + 5 * calls  # tenths of °C
    level = max(0, 80 - calls)
    return (
        "Current Battery Service state:\n  AC powered: false\n  USB powered: true\n  Wireless powered: false\n"
        f"  Dock powered: false\n  status: 2\n  health: 2\n  present: true\n  level: {level}\n  scale: 100\n"
        f"  voltage: 4012\n  temperature: {temp}\n  technology: Li-ion\n"
    )


def thermal(calls: int) -> str:
    status = 0 if calls < 4 else 1
    cpu = 38.0 + calls
    return (
        f"IsStatusOverride: false\nThermalEventListeners:\n\tcallbacks: 2\nThermal Status: {status}\n"
        "Cached temperatures:\n\tTemperature{mValue=99.0, mType=0, mName=cpu-stale, mStatus=0}\n"
        "HAL Ready: true\nHAL connection:\n\tThermalHAL AIDL 1  connected: yes\n"
        "Current temperatures from HAL:\n"
        f"\tTemperature{{mValue={cpu:.1f}, mType=0, mName=cpu0, mStatus={status}}}\n"
        f"\tTemperature{{mValue={cpu - 2:.1f}, mType=0, mName=cpu4, mStatus={status}}}\n"
        "\tTemperature{mValue=31.2, mType=2, mName=battery, mStatus=0}\n"
        f"\tTemperature{{mValue={31.0 + calls / 2:.1f}, mType=3, mName=skin, mStatus=0}}\n"
        "\tTemperature{mValue=-273.0, mType=3, mName=skin-disconnected, mStatus=0}\n"
        "Current cooling devices from HAL:\n\tCoolingDevice{mValue=0, mType=2, mName=cpu0}\n"
        "Temperature static thresholds from HAL:\n"
        "\tTemperatureThreshold{mType=0, mName=cpu0, mHotThrottlingThresholds=[95.0, 100.0]}\n"
        "Temperature{mValue=120.0, mType=0, mName=cpu-after-section, mStatus=0}\n"
    )


def main(argv: list[str]) -> int:
    log = os.environ.get("FAKE_ADB_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(" ".join(argv) + "\n")
    if argv[:1] == ["-s"]:
        argv = argv[2:]
    state = os.environ.get("FAKE_ADB_STATE", "device")
    if state == "missing":
        sys.stderr.write("error: no devices/emulators found\n")
        return 1
    if argv == ["get-state"]:
        print(state)
        return 0
    if state != "device":
        sys.stderr.write(f"error: device {state}\n")
        return 1
    if argv[:1] != ["shell"]:
        return 1
    cmd = argv[1:]
    if os.environ.get("FAKE_ADB_GARBAGE") == "1":
        print("\x00\x07 garbage ::: [[[ ]]] NaN")
        return 0
    counter = os.environ.get("FAKE_ADB_COUNTER")
    calls = len(Path(counter).read_text().splitlines()) if counter and Path(counter).exists() else 0
    if cmd == ["getprop"]:
        sys.stdout.write(GETPROP)
    elif cmd == ["cat", "/proc/meminfo"]:
        sys.stdout.write(MEMINFO)
    elif cmd == ["df", "-k", "/data"]:
        sys.stdout.write(DF)
    elif cmd == ["dumpsys", "battery"]:
        sys.stdout.write(battery(calls))
        if counter:
            with open(counter, "a", encoding="utf-8") as f:
                f.write("x\n")
    elif cmd == ["dumpsys", "thermalservice"] and os.environ.get("FAKE_ADB_NO_THERMAL") == "1":
        sys.stderr.write("Can't find service: thermalservice\n")
        return 1
    elif cmd == ["dumpsys", "thermalservice"]:
        sys.stdout.write(thermal(max(0, calls - 1)))
    else:
        sys.stderr.write("unknown command\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
