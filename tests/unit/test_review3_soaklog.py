"""Review 3: the soak recorder validates raw types BEFORE rounding — no string/bool coercion into signed numbers, and
every bad value is a closed UkiError."""

from __future__ import annotations

from typing import Any

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.runtime.soaklog import SoakRecorder

META: dict[str, Any] = {"protocol": "9.2-v1", "device_id": "d1", "os": "ios", "os_version": "17.0", "night_index": 0,
                        "model_step": "s", "ambient_c": 25.0, "synthetic": True, "planned_tokens": 10,
                        "campaign_id": "c", "started_at": "2026-01-01T22:00:00Z"}  # fmt: skip
SAMPLE: dict[str, Any] = {"t_s": 0.0, "tokens_per_s": 1.0, "thermal_state": "nominal", "battery_pct": 80.0,
                          "charging": True, "rss_mb": 1.0}  # fmt: skip
KEY = b"k" * 32


def _rec() -> SoakRecorder:
    return SoakRecorder.start(META, "k1", KEY)


@pytest.mark.parametrize(
    "patch",
    [{"tokens_per_s": "12.5"}, {"battery_pct": True}, {"t_s": False}, {"rss_mb": "abc"}, {"rss_mb": 10**400},
     {"duty": float("nan")}, {"thermal_headroom": float("inf")}, {"battery_temp_c": "40"}, {"t_s": [1]}],  # fmt: skip
)
def test_bad_sample_values_are_rejected_with_closed_code(patch: dict[str, Any]) -> None:
    with pytest.raises(UkiError) as e:
        _rec().add({**SAMPLE, **patch})
    assert e.value.code is ErrorCode.E_SCHEMA_INVALID


@pytest.mark.parametrize("patch", [{"ambient_c": "25"}, {"ambient_c": True}, {"ambient_c": 10**400},
                                   {"ambient_c": float("nan")}])  # fmt: skip
def test_bad_meta_values_are_rejected_with_closed_code(patch: dict[str, Any]) -> None:
    with pytest.raises(UkiError) as e:
        SoakRecorder.start({**META, **patch}, "k1", KEY)
    assert e.value.code is ErrorCode.E_SCHEMA_INVALID


@pytest.mark.parametrize("patch", [{"duration_min": "1.5"}, {"duration_min": True}, {"duration_min": 10**400}])
def test_bad_outcome_values_are_rejected_with_closed_code(patch: dict[str, Any]) -> None:
    rec = _rec().add(SAMPLE).add({**SAMPLE, "t_s": 30.0})
    with pytest.raises(UkiError) as e:
        rec.finish({"completed": True, "duration_min": 1.0, "tokens_trained": 1, "abort_reason": None, **patch})
    assert e.value.code is ErrorCode.E_SCHEMA_INVALID


def test_valid_values_are_still_rounded_to_signed_precision() -> None:
    rec = _rec().add({**SAMPLE, "t_s": 1.23456, "rss_mb": 7, "duty": None, "battery_temp_c": None})
    s = rec.samples[-1]
    assert s["t_s"] == 1.235 and s["rss_mb"] == 7.0 and s["duty"] is None
