""""Undo last night": the user takes the newest adapter out of service with one tap (store + SDK bridge)."""

from __future__ import annotations

import json
from pathlib import Path

from uki.core.schema import is_valid
from uki.eval.guard import Decision
from uki.runtime.adapters import AdapterStore, BaseSpec, make_header
from uki.sdk import Bridge, DeviceConfig

KEY = b"k" * 32
BASE = BaseSpec("Qwen/Qwen3-0.6B", "c1899de", "tok", "fp32")


def _put(st: AdapterStore, aid: str, scale: float | None = None) -> None:
    st.put(make_header(aid, BASE, rank=8, alpha=16, targets=("auto",), night_index=1, parent=st.current(),
                       dataset_hash="sha256:d", config_hash="sha256:c", tokens_seen=1, seed=42, backend="ref"), b"w")  # fmt: skip
    st.apply(Decision("accepted" if scale is None else "accepted_scaled", scale), aid)


def test_undo_steps_back_through_history_to_the_base_model(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    _put(st, "ad_1")
    _put(st, "ad_2", 0.75)
    assert st.undo() == "ad_1" and st.load_current() is not None and st.load_current()[2] == 1.0
    assert st.undo() is None and st.load_current() is None
    assert st.undo() is None  # no-op on an empty history


def test_undo_by_mistake_is_recoverable_until_the_next_promotion(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    _put(st, "ad_1")
    _put(st, "ad_2")
    st.undo()
    assert (tmp_path / "ad_2").is_dir()
    assert st.apply(Decision("accepted", None), "ad_2") == "ad_2"


def test_undo_survives_a_tampered_pointer_as_base_only(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    _put(st, "ad_1")
    (tmp_path / "current.json").write_text('{"body": "[]", "mac": "00"}')
    assert st.undo() is None and st.current() is None


def _bridge(root: Path, with_store: bool = True) -> Bridge:
    return Bridge(DeviceConfig(root, None, b"s" * 16, adapter_key=KEY if with_store else None,
                               base=BASE if with_store else None))  # fmt: skip


def _undo(br: Bridge) -> dict[str, object]:
    out = json.loads(br.handle(json.dumps({"v": 1, "id": "u", "method": "undo", "params": {"confirm": "undo-last-night"}})))
    assert is_valid("sdk_response.v1", out)
    return out


def test_bridge_undo_reports_the_adapter_now_in_service(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path / "adapters", KEY, BASE)
    _put(st, "ad_1")
    _put(st, "ad_2")
    assert _undo(_bridge(tmp_path))["result"] == {"adapter_in_service": "ad_1"}
    assert _undo(_bridge(tmp_path))["result"] == {"adapter_in_service": None}


def test_bridge_undo_needs_confirmation_and_a_configured_store(tmp_path: Path) -> None:
    br = _bridge(tmp_path)
    out = json.loads(br.handle(json.dumps({"v": 1, "id": "u", "method": "undo", "params": {}})))
    assert out == {"v": 1, "id": "u", "ok": False, "error": "E_SCHEMA_INVALID"}
    assert _undo(_bridge(tmp_path, with_store=False)) == {"v": 1, "id": "u", "ok": False, "error": "E_ADAPTER_INCOMPATIBLE"}


def test_device_config_rejects_a_short_adapter_key(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(ValueError):
        DeviceConfig(tmp_path, None, b"s" * 16, adapter_key=b"short", base=BASE)
