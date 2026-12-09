"""Tamper-evident soak logs (ADR-0015): HMAC-SHA256 over a hash chain of fixed-format sample lines."""

import json

import pytest

from uki.core.errors import UkiError
from uki.core.schema import is_valid
from uki.runtime.soaklog import ALG, DeviceKey, SecretKey, SoakRecorder, verify

KEY = bytes(range(32))
K = {"dev-d1": DeviceKey("d1", SecretKey(KEY))}
META = {"protocol": "9.2-v1", "device_id": "d1", "os": "ios", "os_version": "26", "night_index": 0, "campaign_id": "c1",
        "started_at": "2026-12-09T22:00:00Z",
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
    assert verify(night, K)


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
    assert not verify(night, {**K, "other": DeviceKey("d1", SecretKey(KEY[::-1]))})


def test_wrong_key_unknown_key_or_missing_integrity_fail() -> None:
    night = _night()
    assert not verify(night, {"dev-d1": DeviceKey("d1", SecretKey(KEY[::-1]))})
    assert not verify(night, {})
    assert not verify({k: v for k, v in night.items() if k != "integrity"}, K)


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


# --- security review of ADR-0015 ------------------------------------------------------------------------------------------
def test_a_key_signs_only_for_its_own_device() -> None:
    from uki.runtime.soaklog import DeviceKey, SecretKey

    night = _night()
    assert verify(night, {"dev-d1": DeviceKey("d1", SecretKey(KEY))})
    relabelled_key = {"dev-d1": DeviceKey("d4", SecretKey(KEY))}  # d1's key presented as d4's
    assert not verify(night, relabelled_key)


def test_values_finer_than_the_signed_precision_are_rejected() -> None:
    night = json.loads(json.dumps(_night()))
    night["samples"][0]["battery_pct"] = 80.0004  # same signed line ("80.000"), different value
    assert not verify(night, K)


def test_recorder_rounds_to_the_signed_precision() -> None:
    rec = SoakRecorder.start(META, key_id="dev-d1", key=KEY).add({**_sample(0.0), "tokens_per_s": 1.23456789})
    assert rec.samples[0]["tokens_per_s"] == 1.234568


@pytest.mark.parametrize("patch", [{"os_version": "17.5|5"}, {"model_step": "a|b"}, {"device_id": "d1\n"},
                                   {"campaign_id": "C 1"}, {"started_at": "yesterday"}])  # fmt: skip
def test_meta_free_text_cannot_shift_fields(patch) -> None:
    with pytest.raises(UkiError):
        SoakRecorder.start({**META, **patch}, key_id="dev-d1", key=KEY)


def test_secret_key_never_leaks() -> None:
    import copy
    import dataclasses
    import pickle

    from uki.runtime.soaklog import SecretKey

    rec = SoakRecorder.start(META, key_id="dev-d1", key=KEY)
    for text in (repr(rec), str(dataclasses.asdict(rec)), repr(SecretKey(KEY))):
        assert KEY.hex() not in text and repr(KEY) not in text
    with pytest.raises(TypeError):
        pickle.dumps(SecretKey(KEY))
    assert copy.deepcopy(SecretKey(KEY)) == SecretKey(KEY)


def test_manifest_binds_the_set_of_nights() -> None:
    from uki.runtime.soaklog import sign_manifest, verify_manifest

    heads = [_night()["integrity"]["chain_head"], "ab" * 32]
    m = sign_manifest("c1", "d1", heads, key_id="dev-d1", key=KEY)
    assert verify_manifest(m, K)
    for tamper in ({"n": 1, "chain_heads": heads[:1]}, {"device_id": "d2"}, {"campaign_id": "c2"}):
        assert not verify_manifest({**m, **tamper}, K)


def test_negative_zero_signs_like_zero() -> None:
    from uki.runtime.soaklog import _num

    assert _num(-0.0, ".3f") == _num(0, ".3f") == "0.000"
