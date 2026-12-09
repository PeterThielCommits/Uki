"""Tamper-evident soak logs (ADR-0015): HMAC-SHA256 over a hash chain of fixed-format sample lines."""

import json

import pytest

from uki.core.errors import UkiError
from uki.core.schema import is_valid
from uki.runtime.soaklog import ALG, SoakRecorder, verify

KEY = bytes(range(32))
META = {"protocol": "9.2-v1", "device_id": "d1", "os": "ios", "os_version": "26", "night_index": 0,
        "model_step": "qwen3-1.7b", "ambient_c": 22.0, "synthetic": True, "planned_tokens": 100}  # fmt: skip


def _sample(t: float, tps: float = 1.0, state: str = "nominal") -> dict:
    return {"t_s": t, "tokens_per_s": tps, "thermal_state": state, "battery_temp_c": None, "battery_pct": 80.0,
            "charging": True, "rss_mb": 900.0}  # fmt: skip


def _night(n: int = 5) -> dict:
    rec = SoakRecorder.start(META, key_id="dev-d1", key=KEY)
    for i in range(n):
        rec = rec.add(_sample(30.0 * i))
    return rec.finish({"completed": True, "duration_min": 2.5, "tokens_trained": 150, "abort_reason": None})


def test_signed_log_is_schema_valid_and_verifies() -> None:
    night = _night()
    assert is_valid("soak_night.v1", night) and night["integrity"]["alg"] == ALG
    assert verify(night, {"dev-d1": KEY})


@pytest.mark.parametrize(
    "tamper",
    [lambda n: n["samples"][2].__setitem__("thermal_state", "serious"),
     lambda n: n["samples"][1].__setitem__("tokens_per_s", 2.0),
     lambda n: n["samples"].pop(),
     lambda n: n["samples"].insert(1, _sample(15.0)),
     lambda n: n["meta"].__setitem__("synthetic", False),
     lambda n: n["outcome"].__setitem__("duration_min", 1.0),
     lambda n: n["integrity"].__setitem__("key_id", "other")],
)  # fmt: skip
def test_any_edit_breaks_verification(tamper) -> None:
    night = json.loads(json.dumps(_night()))
    tamper(night)
    assert not verify(night, {"dev-d1": KEY, "other": KEY[::-1]})


def test_wrong_key_unknown_key_or_missing_integrity_fail() -> None:
    night = _night()
    assert not verify(night, {"dev-d1": KEY[::-1]})
    assert not verify(night, {})
    assert not verify({k: v for k, v in night.items() if k != "integrity"}, {"dev-d1": KEY})


def test_recorder_is_immutable_and_rejects_bad_input() -> None:
    rec = SoakRecorder.start(META, key_id="dev-d1", key=KEY)
    rec2 = rec.add(_sample(0.0))
    assert rec.samples == () and len(rec2.samples) == 1
    with pytest.raises(UkiError):
        rec2.add(_sample(0.0))  # t_s must strictly increase
    with pytest.raises(UkiError):
        rec2.add(_sample(30.0, tps=float("nan")))
    with pytest.raises(UkiError):
        rec2.add(_sample(30.0, state="severe"))  # Android word in an iOS log
    with pytest.raises(UkiError):
        rec2.add({**_sample(30.0), "extra": 1})
    with pytest.raises(ValueError):
        SoakRecorder.start(META, key_id="dev-d1", key=b"short")
    with pytest.raises(ValueError):
        SoakRecorder.start(META, key_id="Bad Id", key=KEY)


def test_key_never_appears_in_repr() -> None:
    rec = SoakRecorder.start(META, key_id="dev-d1", key=KEY)
    assert KEY.hex() not in repr(rec) and repr(KEY) not in repr(rec)
