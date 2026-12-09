"""U4: adapter store with compat header + HMAC + rollback pointer (5.5, A.4, I-8); night state machine (8.8).
Evals C17–C21."""

import json
from pathlib import Path

import pytest

from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.eval.guard import Decision
from uki.runtime.adapters import AdapterStore, BaseSpec, LoraSpec, make_header
from uki.runtime.night import PHASES, NightBudget, NightRunner, PhaseOutcome

KEY = b"k" * 32
BASE = BaseSpec("Qwen/Qwen3-1.7B", "70d244c", "tok-hash", "q4_group64")


def _hdr(aid: str, base: BaseSpec = BASE, rank: int = 16, parent: str | None = None):
    return make_header(aid, base, rank=rank, alpha=32, targets=("q_proj", "v_proj"), night_index=1,
                       parent=parent, dataset_hash="sha256:d", config_hash="sha256:c", tokens_seen=10,
                       seed=42, backend="ref")  # fmt: skip


# --- C17 compat + HMAC -------------------------------------------------------------------------------------------------
def test_roundtrip_and_compat(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_1"), b"weights")
    h, w = st.load("ad_1")
    assert w == b"weights" and h.adapter_id == "ad_1"


@pytest.mark.parametrize("field", ["model_id", "revision_sha", "tokenizer_hash", "quant"])
def test_incompatible_base_refused(tmp_path: Path, field: str) -> None:
    other = BaseSpec(**{**BASE.__dict__, field: "other"})
    AdapterStore(tmp_path, KEY, other).put(_hdr("ad_1", base=other), b"w")
    with pytest.raises(UkiError) as e:
        AdapterStore(tmp_path, KEY, BASE).load("ad_1")
    assert e.value.code is ErrorCode.E_ADAPTER_INCOMPATIBLE


def test_tampered_weights_or_header_refused(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    d = st.put(_hdr("ad_1"), b"weights")
    (d / "weights.bin").write_bytes(b"evil")
    with pytest.raises(UkiError) as e:
        st.load("ad_1")
    assert e.value.code is ErrorCode.E_CHECKPOINT_CORRUPT
    d2 = st.put(_hdr("ad_2"), b"w")
    h = json.loads((d2 / "header.json").read_text())
    h["lora"]["rank"] = 64
    (d2 / "header.json").write_text(json.dumps(h))
    with pytest.raises(UkiError):
        st.load("ad_2")


def test_wrong_key_refused(tmp_path: Path) -> None:
    AdapterStore(tmp_path, KEY, BASE).put(_hdr("ad_1"), b"w")
    with pytest.raises(UkiError):
        AdapterStore(tmp_path, b"x" * 32, BASE).load("ad_1")


def test_short_key_and_bad_id_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AdapterStore(tmp_path, b"short", BASE)
    st = AdapterStore(tmp_path, KEY, BASE)
    for bad in ("../x", "ad 1", ""):
        with pytest.raises(ValueError):
            st.put(_hdr(bad), b"w")


def test_header_validates_against_schema() -> None:
    assert is_valid("adapter_header.v1", _hdr("ad_1").model_dump(mode="json"))


# --- C18 rollback pointer -----------------------------------------------------------------------------------------------
def test_degraded_adapter_never_becomes_current(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_1"), b"good")
    assert st.apply(Decision("accepted", scale=1.0), "ad_1") == "ad_1"
    st.put(_hdr("ad_2", parent="ad_1"), b"bad")
    assert st.apply(Decision("rolled_back", reason=ErrorCode.E_GUARD_FAILED_GENERAL), "ad_2") == "ad_1"
    assert st.current() == "ad_1"


def test_scaled_accept_records_scale(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_1"), b"w")
    st.apply(Decision("accepted_scaled", scale=0.75), "ad_1")
    got = st.load_current()
    assert st.current() == "ad_1" and got is not None and got[2] == 0.75


def test_current_pointing_to_corrupt_adapter_falls_back(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_1"), b"w1")
    st.apply(Decision("accepted", scale=1.0), "ad_1")
    d2 = st.put(_hdr("ad_2", parent="ad_1"), b"w2")
    st.apply(Decision("accepted", scale=1.0), "ad_2")
    (d2 / "weights.bin").write_bytes(b"rot")
    assert st.load_current()[0].adapter_id == "ad_1"


def test_no_accepted_adapter_means_base_only(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    assert st.current() is None and st.load_current() is None


def test_history_is_pruned_to_k(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE, keep_accepted=2)
    for i in range(5):
        st.put(_hdr(f"ad_{i}"), b"w")
        st.apply(Decision("accepted", scale=1.0), f"ad_{i}")
    assert st.accepted_history() == ("ad_3", "ad_4")
    assert not (tmp_path / "ad_0").exists()


# --- C19/C20 night state machine ------------------------------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _phases(clock: Clock, log: list[str], cost: dict[str, float] | None = None, fail: dict[str, ErrorCode] | None = None):
    cost, fail = cost or {}, dict(fail or {})

    def make(name: str):
        def run(ctx):
            log.append(name)
            clock.t += cost.get(name, 60.0)
            if name in fail:
                raise UkiError(fail.pop(name))
            return PhaseOutcome(done=True, counts={f"{name.lower()}_ok": 1})
        return run
    return {p: make(p) for p in PHASES}


def test_full_night_runs_all_phases_in_order(tmp_path: Path) -> None:
    clock, log = Clock(), []
    r = NightRunner(tmp_path / "night_state.json", _phases(clock, log), NightBudget(), clock)
    rep = r.run("2026-12-09")
    assert log == list(PHASES)
    assert rep["abort_reason"] is None and rep["night_id"] == "2026-12-09"


def test_abort_then_resume_skips_completed_phases(tmp_path: Path) -> None:
    clock, log = Clock(), []
    path = tmp_path / "night_state.json"
    rep = NightRunner(path, _phases(clock, log, fail={"GUARD": ErrorCode.E_NOT_CHARGING}), NightBudget(), clock).run("n1")
    assert rep["abort_reason"] == "E_NOT_CHARGING"
    log.clear()
    rep2 = NightRunner(path, _phases(clock, log), NightBudget(), clock).run("n1")
    assert log == ["PRECHECK", "GUARD", "DECIDE", "REPORT", "CLEANUP"]  # precheck always re-runs
    assert rep2["abort_reason"] is None


def test_new_night_starts_fresh(tmp_path: Path) -> None:
    clock, log = Clock(), []
    path = tmp_path / "s.json"
    NightRunner(path, _phases(clock, log, fail={"TRAIN": ErrorCode.E_USER_ACTIVE}), NightBudget(), clock).run("n1")
    log.clear()
    NightRunner(path, _phases(clock, log), NightBudget(), clock).run("n2")
    assert log == list(PHASES)


def test_train_incomplete_continues_next_window(tmp_path: Path) -> None:
    clock, log = Clock(), []
    ph = _phases(clock, log)
    calls = {"n": 0}

    def train(ctx):
        calls["n"] += 1
        log.append("TRAIN")
        return PhaseOutcome(done=calls["n"] >= 2, counts={"steps": 10})

    ph["TRAIN"] = train
    path = tmp_path / "s.json"
    rep = NightRunner(path, ph, NightBudget(), clock).run("n1")
    assert rep["abort_reason"] == "E_WINDOW_EXHAUSTED" and "GUARD" not in log
    rep = NightRunner(path, ph, NightBudget(), clock).run("n1")
    assert rep["abort_reason"] is None and rep["counts"]["steps"] == 20


def test_slow_prep_shrinks_train_not_guard(tmp_path: Path) -> None:
    clock, log = Clock(), []
    seen = {}
    ph = _phases(clock, log, cost={"INGEST_DELTA": 50 * 60})

    def train(ctx):
        seen["deadline"] = ctx.train_deadline_s
        seen["now"] = clock()
        return PhaseOutcome(done=True)

    ph["TRAIN"] = train
    b = NightBudget()
    NightRunner(tmp_path / "s.json", ph, b, clock).run("n1")
    tail = (b.guard_min + b.finalize_min + b.reserve_min) * 60
    assert seen["deadline"] == b.window_min * 60 - tail
    assert seen["deadline"] - seen["now"] < b.train_min * 60


def test_non_night_error_code_is_backend_error(tmp_path: Path) -> None:
    clock, log = Clock(), []
    ph = _phases(clock, log)

    def boom(ctx):
        raise RuntimeError("secret user text must not leak")

    ph["DATASET_DELTA"] = boom
    rep = NightRunner(tmp_path / "s.json", ph, NightBudget(), clock).run("n1")
    assert rep["abort_reason"] == "E_BACKEND_ERROR"
    assert "secret" not in (tmp_path / "s.json").read_text()


# --- C21 report: schema + no text ----------------------------------------------------------------------------------------
def test_report_is_schema_valid_and_numeric_only(tmp_path: Path) -> None:
    clock, log = Clock(), []
    rep = NightRunner(tmp_path / "s.json", _phases(clock, log), NightBudget(), clock).run("2026-12-09")
    assert is_valid("night_report.v1", rep)
    assert all(isinstance(v, int | float) for v in rep["counts"].values())


def test_report_schema_rejects_text_in_counts() -> None:
    bad = {"night_id": "n", "abort_reason": None, "phases_min": {}, "counts": {"x": "hello user"},
           "completed": [], "mode": None}  # fmt: skip
    assert not is_valid("night_report.v1", bad)


def test_counts_with_text_are_rejected_at_runtime(tmp_path: Path) -> None:
    clock, log = Clock(), []
    ph = _phases(clock, log)
    ph["SCRUB"] = lambda ctx: PhaseOutcome(done=True, counts={"leak": "user text"})  # type: ignore[dict-item]
    rep = NightRunner(tmp_path / "s.json", ph, NightBudget(), clock).run("n1")
    assert rep["abort_reason"] == "E_BACKEND_ERROR"


# --- review regressions ----------------------------------------------------------------------------------------------
def test_signed_adapter_copied_under_accepted_name_is_refused(tmp_path: Path) -> None:
    import shutil

    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_good"), b"GOOD")
    st.apply(Decision("accepted", scale=1.0), "ad_good")
    st.put(_hdr("ad_bad"), b"BAD")
    st.apply(Decision("rolled_back", reason=ErrorCode.E_GUARD_FAILED_GENERAL), "ad_bad")
    for n in ("header.json", "weights.bin", "hmac"):
        shutil.copy(tmp_path / "ad_bad" / n, tmp_path / "ad_good" / n)
    assert st.load_current() is None  # never serves the rejected weights


def test_tampered_pointer_fails_safe_to_base(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_1"), b"w")
    st.apply(Decision("accepted", scale=1.0), "ad_1")
    doc = json.loads((tmp_path / "current.json").read_text())
    doc["body"] = doc["body"].replace("1.0", "1e9")
    (tmp_path / "current.json").write_text(json.dumps(doc))
    assert st.current() is None and st.load_current() is None
    (tmp_path / "current.json").write_text("{not json")
    assert st.current() is None


def test_fallback_uses_its_own_scale(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_1"), b"w1")
    st.apply(Decision("accepted", scale=1.0), "ad_1")
    d2 = st.put(_hdr("ad_2", parent="ad_1"), b"w2")
    st.apply(Decision("accepted_scaled", scale=0.5), "ad_2")
    (d2 / "weights.bin").write_bytes(b"rot")
    got = st.load_current()
    assert got is not None and got[0].adapter_id == "ad_1" and got[2] == 1.0


def test_apply_is_idempotent(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    for i in (1, 2, 3):
        st.put(_hdr(f"ad_{i}"), b"w")
        st.apply(Decision("accepted", scale=1.0), f"ad_{i}")
    st.apply(Decision("accepted", scale=1.0), "ad_3")  # DECIDE re-run after a crash
    assert st.accepted_history() == ("ad_1", "ad_2", "ad_3")


def test_lora_shape_mismatch_is_incompatible(tmp_path: Path) -> None:
    AdapterStore(tmp_path, KEY, BASE).put(_hdr("ad_1", rank=64), b"w")
    st = AdapterStore(tmp_path, KEY, BASE, LoraSpec(16, 32, ("q_proj", "v_proj")))
    with pytest.raises(UkiError) as e:
        st.load("ad_1")
    assert e.value.code is ErrorCode.E_ADAPTER_INCOMPATIBLE


def test_put_never_overwrites(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    st.put(_hdr("ad_1"), b"w")
    with pytest.raises(ValueError):
        st.put(_hdr("ad_1"), b"evil")
    assert st.load("ad_1")[1] == b"w"


def test_symlinked_weights_refused(tmp_path: Path) -> None:
    st = AdapterStore(tmp_path, KEY, BASE)
    d = st.put(_hdr("ad_1"), b"w")
    (d / "weights.bin").unlink()
    (d / "weights.bin").symlink_to("/dev/zero")
    with pytest.raises(UkiError):
        st.load("ad_1")


@pytest.mark.parametrize("bad", [
    {"completed": ["PRECHECK", "INGEST_DELTA", "SCRUB", "DATASET_DELTA", "PLAN", "TRAIN", "DECIDE"]},  # GUARD skipped
    {"counts": "x"},
    {"completed": "PRECHECK"},
])  # fmt: skip
def test_tampered_night_state_restarts_night(tmp_path: Path, bad: dict) -> None:
    clock, log = Clock(), []
    path = tmp_path / "s.json"
    NightRunner(path, _phases(clock, log, fail={"TRAIN": ErrorCode.E_USER_ACTIVE}), NightBudget(), clock).run("n1")
    st = json.loads(path.read_text())
    path.write_text(json.dumps({**st, **bad}))
    log.clear()
    rep = NightRunner(path, _phases(clock, log), NightBudget(), clock).run("n1")
    assert log == list(PHASES) and rep["abort_reason"] is None


def test_non_dict_state_file_does_not_block_nights(tmp_path: Path) -> None:
    clock, log = Clock(), []
    path = tmp_path / "s.json"
    path.write_text("[1, 2]")
    assert NightRunner(path, _phases(clock, log), NightBudget(), clock).run("n1")["abort_reason"] is None


def test_precheck_counts_not_summed_across_windows(tmp_path: Path) -> None:
    clock, log = Clock(), []
    path = tmp_path / "s.json"
    NightRunner(path, _phases(clock, log, fail={"GUARD": ErrorCode.E_NOT_CHARGING}), NightBudget(), clock).run("n1")
    rep = NightRunner(path, _phases(clock, log), NightBudget(), clock).run("n1")
    assert rep["counts"]["precheck_ok"] == 1
