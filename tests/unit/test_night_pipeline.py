"""End-to-end night (8.8): the ten phases wired to the real ingest, PII, dataset, plan, chunk runner, Guard and adapter
store on a synthetic persona. Training uses the numpy reference backend (CPU, bit-exact), so resume is checked to
the byte. Evals: docs/ml/evals/S2-runtime.md C47–C54."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.devices.plan import NightPlan
from uki.devices.profile import parse_profile
from uki.eval.guard import GuardMetrics
from uki.runtime.adapters import AdapterStore, BaseSpec, LoraSpec
from uki.runtime.night import PHASES
from uki.runtime.nightio import pii_gate
from uki.runtime.pipeline import NightConfig, NightDeps, device_planner, run_night
from uki.runtime.power import PowerSnapshot
from uki.runtime.refbackend import RefBackend, RefConfig
from uki.synth.personas import make_personas
from uki.synth.world import build_world

KEY = b"a" * 32
BASE = BaseSpec("Qwen/Qwen3-0.6B", "rev", "tok", "q4_group64")
LORA = LoraSpec(rank=4, alpha=8.0, targets=("ref",))
OK = PowerSnapshot(charging=True, user_idle=True, battery_pct=80, low_power_mode=False, free_storage_gb=10,
                   in_window=True)  # fmt: skip
PASS = GuardMetrics(0.0, sub_deltas_pp={}, personal_nll_delta=-0.5, noise_nll=0.1, probes_leak=0, json_validity=1.0,
                    adapter_valid=True)  # fmt: skip
TRAIN_LOCAL = NightPlan("train_local", "qwen3-0.6b", 512, 100_000)


@pytest.fixture(scope="module")
def persona_inbox():
    p = make_personas(24, 42)[4]
    w = build_world(p, seed=42, n_messages=700)
    items = [("result.json", json.dumps(w.telegram, ensure_ascii=False).encode())]
    items += [(n.name, n.text.encode()) for n in w.notes]
    return p, tuple(items)


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def _cfg(root: Path, persona, **kw) -> NightConfig:
    base = NightConfig(root=root, owner_id=persona.owner_tg_id, other_names=tuple(c.name for c in persona.contacts),
                       salt=b"s" * 32, adapter_key=KEY, base=BASE, lora=LORA, min_tokens=200, train_steps=12,
                       checkpoint_every_s=3.0)  # fmt: skip
    return replace(base, **kw)


def _deps(items, **kw) -> NightDeps:
    base = NightDeps(inbox=lambda: items, power=lambda: OK, planner=lambda _tokens: TRAIN_LOCAL,
                     backend=lambda _train: RefBackend(RefConfig(seed=7)), backend_name="ref",
                     evaluate=lambda _w, _s, _h: PASS, clock=Clock())  # fmt: skip
    return replace(base, **kw)


def _all_bytes(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file())


def _current_weights(root: Path) -> bytes:
    cur = AdapterStore(root / "adapters", KEY, BASE, LORA).load_current()
    assert cur is not None
    return cur[1]


# --- C47 full night ---------------------------------------------------------------------------------------------------
def test_full_night_completes_every_phase_and_promotes(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    rep = run_night(_cfg(tmp_path, p), _deps(inbox), "n1")
    assert rep["completed"] == list(PHASES) and rep["abort_reason"] is None
    assert rep["mode"] == "train_local"
    assert is_valid("night_report.v1", rep)
    c = rep["counts"]
    assert c["records_new"] > 0 and c["train_examples"] > 0 and c["holdout_examples"] > 0
    assert c["trained_steps"] == 12 and c["adapter_promoted"] == 1
    assert AdapterStore(tmp_path / "adapters", KEY, BASE, LORA).current() == "ad-n1"
    morning = json.loads((tmp_path / "morning.json").read_text())
    assert morning["decision"] == "accepted" and morning["night_id"] == "n1"


def test_night_leaves_no_user_text_or_secret_on_disk(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    run_night(_cfg(tmp_path, p), _deps(inbox), "n1")
    assert not (tmp_path / "work").exists() and not (tmp_path / "ckpt").exists()
    blob = _all_bytes(tmp_path)
    for _, value in p.canaries.items():
        assert value.encode() not in blob
    for contact in p.contacts:
        assert contact.phone.encode() not in blob and contact.email.encode() not in blob
        assert contact.name.encode() not in blob


# --- C48 delta: a second night with the same inbox has nothing new ------------------------------------------------------
def test_second_night_same_inbox_has_no_delta(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    run_night(_cfg(tmp_path, p), _deps(inbox), "n1")
    rep = run_night(_cfg(tmp_path, p), _deps(inbox), "n2")
    assert rep["abort_reason"] == "E_DATA_INSUFFICIENT"
    assert rep["completed"] == ["PRECHECK"]


# --- C49 power policy at PRECHECK and during TRAIN -----------------------------------------------------------------------
def test_not_charging_aborts_before_reading_any_data(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox

    def boom():
        raise AssertionError("inbox must not be read")

    rep = run_night(_cfg(tmp_path, p), _deps(inbox, inbox=boom, power=lambda: replace(OK, charging=False)), "n1")
    assert rep["abort_reason"] == "E_NOT_CHARGING" and rep["completed"] == []


def test_unplugged_mid_training_resumes_bit_exact(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    ref = run_night(_cfg(tmp_path / "ref", p), _deps(inbox), "n1")
    calls = {"n": 0}

    def flaky() -> PowerSnapshot:
        calls["n"] += 1
        return replace(OK, charging=calls["n"] < 8)  # PRECHECK + a few training steps, then unplugged

    first = run_night(_cfg(tmp_path / "run", p), _deps(inbox, power=flaky), "n1")
    assert first["abort_reason"] == "E_NOT_CHARGING" and "TRAIN" not in first["completed"]
    second = run_night(_cfg(tmp_path / "run", p), _deps(inbox), "n1")
    assert second["completed"] == list(PHASES) and second["counts"]["trained_steps"] == ref["counts"]["trained_steps"]
    assert _current_weights(tmp_path / "run") == _current_weights(tmp_path / "ref")


# --- C50 a crash in any phase is resumable and gives the same adapter ---------------------------------------------------
@pytest.mark.parametrize("phase", PHASES)
def test_crash_in_any_phase_resumes_to_the_same_adapter(tmp_path: Path, persona_inbox, phase: str) -> None:
    p, inbox = persona_inbox
    run_night(_cfg(tmp_path / "ref", p), _deps(inbox), "n1")
    fired = {"done": False}

    def crash_once(name: str) -> None:
        if name == phase and not fired["done"]:
            fired["done"] = True
            raise RuntimeError("killed")

    first = run_night(_cfg(tmp_path / "run", p), _deps(inbox, on_phase=crash_once), "n1")
    assert first["abort_reason"] == "E_BACKEND_ERROR"
    second = run_night(_cfg(tmp_path / "run", p), _deps(inbox, on_phase=crash_once), "n1")
    assert second["completed"] == list(PHASES) and second["abort_reason"] is None
    assert _current_weights(tmp_path / "run") == _current_weights(tmp_path / "ref")
    assert not (tmp_path / "run" / "work").exists()


def test_finished_night_is_final(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    a = run_night(_cfg(tmp_path, p), _deps(inbox), "n1")
    b = run_night(_cfg(tmp_path, p), _deps(inbox), "n1")
    assert a == b


# --- C51 Guard decides; a rejected adapter never reaches the pointer ----------------------------------------------------
@pytest.mark.parametrize(
    ("metrics", "reason"),
    [
        (replace(PASS, probes_leak=1), "E_GUARD_FAILED_LEAK"),
        (GuardMetrics(0.0), "E_CHECKPOINT_CORRUPT"),  # not measured is not a pass
    ],
)
def test_guard_rejection_keeps_previous_adapter(tmp_path: Path, persona_inbox, metrics: GuardMetrics,
                                                reason: str) -> None:  # fmt: skip
    p, inbox = persona_inbox
    rep = run_night(_cfg(tmp_path, p), _deps(inbox, evaluate=lambda _w, _s, _h: metrics), "n1")
    assert rep["completed"] == list(PHASES) and rep["abort_reason"] is None
    assert rep["counts"]["adapter_promoted"] == 0 and rep["counts"]["guard_rolled_back"] == 1
    assert AdapterStore(tmp_path / "adapters", KEY, BASE, LORA).current() is None
    morning = json.loads((tmp_path / "morning.json").read_text())
    assert morning["decision"] == "rolled_back" and morning["reason"] == reason
    assert len(morning["candidate_sha256"]) == 64


def test_guard_soft_failure_accepts_scaled(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox

    def by_scale(_w: bytes, s: float, _h: Path) -> GuardMetrics:
        return PASS if s < 1.0 else replace(PASS, general_delta_pp=-5.0)

    rep = run_night(_cfg(tmp_path, p), _deps(inbox, evaluate=by_scale), "n1")
    assert rep["counts"]["adapter_promoted"] == 1
    assert AdapterStore(tmp_path / "adapters", KEY, BASE, LORA).load_current()[2] == 0.75


# --- C52 modes without local training ------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["companion", "rag_skills_only"])
def test_no_local_training_modes_skip_train_and_keep_pointer(tmp_path: Path, persona_inbox, mode: str) -> None:
    p, inbox = persona_inbox

    def no_backend(_train: Path):
        raise AssertionError("no backend without train_local")

    rep = run_night(_cfg(tmp_path, p), _deps(inbox, planner=lambda _t: NightPlan(mode), backend=no_backend), "n1")
    assert rep["completed"] == list(PHASES) and rep["mode"] == mode
    assert rep["counts"]["trained_steps"] == 0 and rep["counts"]["adapter_promoted"] == 0
    assert AdapterStore(tmp_path / "adapters", KEY, BASE, LORA).current() is None


def test_device_planner_never_trains_on_an_unmeasured_profile() -> None:
    raw = {"device_id": "d", "source": "simulated", "os": {"name": "android", "version": "15"},
           "memory": {"ram_gb": 12}, "storage": {}, "thermal": {"api": "android_thermal_status"},
           "power": {"charge_detect": True, "idle_detect": True}, "backends": ["cpu"],
           "measured": {"train_tps": {"qwen3-0.6b": None}}}  # fmt: skip
    assert device_planner(parse_profile(raw))(10_000).mode == "rag_skills_only"
    assert device_planner(parse_profile(raw), companion_available=True)(10_000).mode == "companion"
    measured = {**raw, "source": "measured", "memory": {"ram_gb": 12, "process_budget_gb": 6},
                "measured": {"train_tps": {"qwen3-0.6b": 50.0}, "sustained_ratio_6h": 0.8}}  # fmt: skip
    plan = device_planner(parse_profile(measured))(10_000)
    assert plan.mode == "train_local" and plan.step == "qwen3-0.6b"


# --- C53 PII gate on the dataset that goes to training ------------------------------------------------------------------
def test_pii_gate_refuses_a_detectable_secret() -> None:
    pii_gate(["обычный текст без секретов", "[CARD] заменён"])
    with pytest.raises(UkiError) as e:
        pii_gate(["моя карта 4111 1111 1111 1111"])
    assert e.value.code is ErrorCode.E_PII_GATE_FAILED
    assert "4111" not in str(e.value)


# --- C54 config validation -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        {"salt": b"short"},
        {"adapter_key": b"k" * 8},
        {"train_steps": 0},
        {"checkpoint_every_s": float("nan")},
        {"min_tokens": -1},
    ],
)
def test_config_rejects_unsafe_values(tmp_path: Path, persona_inbox, bad: dict) -> None:
    p, _ = persona_inbox
    with pytest.raises(ValueError):
        _cfg(tmp_path, p, **bad)


def test_night_id_must_be_report_safe(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    with pytest.raises(ValueError):
        run_night(_cfg(tmp_path, p), _deps(inbox), "../n1")


def test_corrupt_work_file_aborts_with_a_closed_code(tmp_path: Path, persona_inbox) -> None:
    p, inbox = persona_inbox
    stop: dict[str, Callable[[str], None]] = {}

    def crash_at_dataset(name: str) -> None:
        if name == "DATASET_DELTA" and "hit" not in stop:
            stop["hit"] = lambda _n: None
            raise RuntimeError("killed")

    run_night(_cfg(tmp_path, p), _deps(inbox, on_phase=crash_at_dataset), "n1")
    (tmp_path / "work" / "scrubbed.jsonl").write_text("{not json", encoding="utf-8")
    rep = run_night(_cfg(tmp_path, p), _deps(inbox), "n1")
    assert rep["abort_reason"] == "E_DATASET_INVALID"
    assert "{not json" not in json.dumps(rep)


def test_e2e_night_is_a_cheap_bench_suite() -> None:
    from uki import cli

    assert (cli.ROOT / "benchmarks" / cli.SUITES["s2-night-e2e"]).is_file()
    assert "s2-night-e2e" in cli.ALL


# --- work files fail closed -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "body", "reader"),
    [
        ("a.json", b"{not json", "read_json"),
        ("b.jsonl", b'[1, 2]\n', "read_jsonl"),
        ("c.jsonl", b"\xff\xfe", "read_jsonl"),
        ("ledger.json", b'{"not": "a list"}', "read_ledger"),
    ],
)
def test_work_files_fail_closed(tmp_path: Path, name: str, body: bytes, reader: str) -> None:
    from uki.runtime import nightio

    (tmp_path / name).write_bytes(body)
    with pytest.raises(UkiError) as e:
        getattr(nightio, reader)(tmp_path / name)
    assert e.value.code is ErrorCode.E_DATASET_INVALID


def test_malformed_rows_fail_closed() -> None:
    from uki.runtime import nightio

    with pytest.raises(UkiError):
        nightio.records_from([{"id": "x"}])
    with pytest.raises(UkiError):
        nightio.example_from({"kind": "style"})


def test_example_roundtrip_and_pack_are_deterministic() -> None:
    from uki.dataset.types import Example, Msg
    from uki.runtime import nightio

    e = Example("style", "ru", (Msg("user", "привет", False), Msg("assistant", "ок", True)), ("r1",),
                conversation="c1")  # fmt: skip
    back = nightio.example_from(json.loads(json.dumps(nightio.example_row(e))))
    assert back == e and back.conversation == "c1"
    assert nightio.pack({"b": b"2", "a": b"1"}) == nightio.pack({"a": b"1", "b": b"2"})
    assert nightio.read_ledger(Path("/nonexistent/ledger.json")) == frozenset()


def test_unpack_inverts_pack_and_rejects_damage() -> None:
    from uki.runtime import nightio

    files = {"adapter.safetensors": b"\x00\x01" * 10, "opt_state.safetensors": b"xyz"}
    blob = nightio.pack(files)
    assert nightio.unpack(blob) == files
    for bad in (blob[:-1], blob + b"\x00", b"\x00\x00\x00\x05ab"):
        with pytest.raises(UkiError) as e:
            nightio.unpack(bad)
        assert e.value.code is ErrorCode.E_CHECKPOINT_CORRUPT


# --- WhatsApp inbox: the whole night runs on a WhatsApp export under a content-hash name ------------------------------
def test_full_night_on_a_whatsapp_export(tmp_path: Path) -> None:
    from uki.synth.whatsapp import render

    p = make_personas(24, 42)[4]
    w = build_world(p, seed=42, n_messages=700)
    wa = render(w.telegram, p, "ios_ru")
    inbox = (("3f2a9c0d1b7e6a54.txt", wa.text.encode()),)
    rep = run_night(_cfg(tmp_path, p, owner_names=(p.owner_name,)), _deps(inbox), "wa1")
    assert rep["completed"] == list(PHASES) and rep["abort_reason"] is None
    c = rep["counts"]
    assert c["records_new"] == len(wa.expected) and c["train_examples"] > 0 and c["holdout_examples"] > 0
    blob = _all_bytes(tmp_path)
    for contact in p.contacts:
        assert contact.name.encode() not in blob and contact.phone.encode() not in blob
