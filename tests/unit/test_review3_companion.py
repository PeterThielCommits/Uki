"""Review 3: every malformed companion message after pairing aborts the session with a closed code; non-finite or
non-positive limits are refused (NaN comparisons are always False and would switch the limit off)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from uki.companion.pairing import AttemptLedger, PairingPolicy
from uki.companion.session import CompanionSession, Limits, SessionState
from uki.core.errors import ErrorCode, UkiError
from uki.runtime.chunk import ChunkLimits

PEER = "192.168.1.20"
OFFER = {"base_id": "qwen3-0.6b", "steps": 10, "seq": 128}


def _paired(tmp_path: Path) -> CompanionSession:
    s = CompanionSession(tmp_path, "qwen3-0.6b", lambda: 0.0, Limits())
    s.pair(PEER, True)
    return s


@pytest.mark.parametrize(
    "plan",
    [json.loads('["base_id", "steps", "seq"]'), "base_id", None, 42, {"base_id": ["x"], "steps": 1, "seq": 64},
     {"base_id": {"a": 1}, "steps": 1, "seq": 64}],  # fmt: skip
)
def test_malformed_offer_aborts_with_closed_code(tmp_path: Path, plan: Any) -> None:
    s = _paired(tmp_path)
    with pytest.raises(UkiError) as e:
        s.offer(plan, PEER)
    assert e.value.code is ErrorCode.E_DATASET_INVALID
    assert s.state is SessionState.ABORTED
    with pytest.raises(UkiError):
        s.offer(OFFER, PEER)  # no second chance after a malformed message


def _training(tmp_path: Path) -> CompanionSession:
    s = _paired(tmp_path)
    s.offer(OFFER, PEER)
    ex = {"id": f"ex_{0:016x}", "kind": "style", "lang": "ru", "source_ref": ["r"], "quality": {"pii_clean": True},
          "messages": [{"role": "user", "content": "Ответь", "train": False},
                       {"role": "assistant", "content": "Привет, как дела?", "train": True}]}  # fmt: skip
    blob = json.dumps(ex, ensure_ascii=False).encode()
    s.upload(blob, hashlib.sha256(blob).hexdigest(), PEER)
    s.start_training(PEER)
    return s


@pytest.mark.parametrize("adapter", [None, 42, "a string", [1, 2]])
def test_non_bytes_adapter_aborts_and_wipes(tmp_path: Path, adapter: Any) -> None:
    s = _training(tmp_path)
    workdir = s.workdir
    with pytest.raises(UkiError) as e:
        s.return_adapter(adapter, PEER)
    assert e.value.code is ErrorCode.E_BACKEND_ERROR
    assert s.state is SessionState.WIPED and workdir is not None and not workdir.exists()


def test_valid_adapter_still_returned(tmp_path: Path) -> None:
    s = _training(tmp_path)
    assert s.return_adapter(b"lora", PEER) == b"lora"
    assert s.state is SessionState.WIPED


# --- 9: non-finite limits ----------------------------------------------------------------------------------------------
NAN, INF = math.nan, math.inf


@pytest.mark.parametrize(
    "kw",
    [{"max_seconds": NAN}, {"checkpoint_every_s": NAN}, {"max_seconds": INF}, {"checkpoint_every_s": INF},
     {"max_steps": 0}, {"max_seconds": -1.0}],  # fmt: skip
)
def test_chunk_limits_reject_non_finite(kw: dict[str, float]) -> None:
    base: dict[str, Any] = {"max_steps": 10, "max_seconds": 60.0, "checkpoint_every_s": 10.0}
    with pytest.raises(ValueError):
        ChunkLimits(**{**base, **kw})


@pytest.mark.parametrize("kw", [{"ttl_s": NAN}, {"ttl_s": INF}, {"ttl_s": 0.0}, {"max_attempts": 0}])
def test_pairing_policy_rejects_non_finite(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PairingPolicy(**kw)  # type: ignore[arg-type]


@pytest.mark.parametrize("window_s", [NAN, INF, 0.0])
def test_attempt_ledger_rejects_non_finite(window_s: float) -> None:
    with pytest.raises(ValueError):
        AttemptLedger(lambda: 0.0, window_s=window_s)


@pytest.mark.parametrize(
    "kw",
    [{"state_timeout_s": NAN}, {"state_timeout_s": INF}, {"state_timeout_s": 0.0}, {"max_steps": 0},
     {"seq_range": (NAN, 64)}, {"max_upload_bytes": NAN}],  # fmt: skip
)
def test_companion_limits_reject_non_finite(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Limits(**kw)
