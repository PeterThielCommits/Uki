"""Cross-language check (CI): nights written by the Java night loop on a simulated phone must verify with the Python
soak-log verifier and read cleanly in the Gate 2 analyzer.

    (cd android && ./gradlew :core:test)   # writes android/core/build/sim-nights/night-sim-*.json
    python tools/soak/verify_sim_nights.py

The test key is the one in android/core/src/test/.../NightLoopTest.java (bytes 0x40..0x5f): test-only, signs
simulated nights that are marked synthetic and never count for Gate 2.
"""

from __future__ import annotations

import sys
from pathlib import Path

from uki.eval.gate2 import analyze_night, load_criteria, load_night
from uki.runtime.soaklog import DeviceKey, SecretKey, verify

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "android" / "core" / "build" / "sim-nights"
TEST_KEY = DeviceKey("sim-android", SecretKey(bytes(0x40 + i for i in range(32))))
# what each simulated night is expected to fail by the gate's rules (synthetic is allowed for this check)
EXPECTED = {
    "night-sim-cool-001.json": (),
    "night-sim-hot-000.json": ("not_completed",),
    "night-sim-killed-003.json": ("not_completed",),
    "night-sim-unplug-002.json": ("not_completed",),
}


def main() -> int:
    crit = load_criteria(ROOT / "configs" / "gate2_criteria.yaml")
    keys = {"sim-key": TEST_KEY}
    bad = 0
    for name, want in EXPECTED.items():
        path = LOGS / name
        if not path.exists():
            print(f"MISSING {name}: run the android core tests first")
            bad += 1
            continue
        night = load_night(path)
        ok = verify(night, keys)
        res = analyze_night(night, crit, keys, allow_synthetic=True)
        status = "ok" if ok and res.failures == want else "FAIL"
        bad += status != "ok"
        print(f"{status} {name}: verify={ok} failures={res.failures} expected={want}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
