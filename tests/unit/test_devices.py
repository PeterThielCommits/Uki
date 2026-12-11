"""U1: DeviceProfile (5.2) + PlanSolver (5.3). Evals C1–C6 in docs/ml/evals/S2-runtime.md."""

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.core.errors import ErrorCode, UkiError
from uki.devices.ladder import QWEN3_LADDER, ModelStep, infer_memory_gb, train_memory_gb
from uki.devices.plan import NightWindow, solve
from uki.devices.profile import DeviceProfile, load_profile, parse_profile

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "devices"


def _profile(ram: float = 8.0, budget: float | None = 3.0, tps: dict | None = None, sustained: float | None = 0.8,
             source: str = "measured") -> DeviceProfile:  # fmt: skip
    return parse_profile({
        "device_id": "t-1", "source": source, "os": {"name": "android", "version": "14"},
        "memory": {"ram_gb": ram, "process_budget_gb": budget}, "storage": {"free_gb": 20.0},
        "thermal": {"api": "android_thermal_status", "headroom_api": True},
        "power": {"charge_detect": True, "idle_detect": True}, "backends": ["ggml_cpu"],
        "measured": {"train_tps": tps or {}, "sustained_ratio_6h": sustained},
    })  # fmt: skip


# --- C1 profile validation -------------------------------------------------------------------------------------------
def test_profile_rejects_unknown_fields() -> None:
    raw = _profile().model_dump()
    raw["memory"]["swap_magic"] = 1
    with pytest.raises(UkiError) as e:
        parse_profile(raw)
    assert e.value.code is ErrorCode.E_SCHEMA_INVALID


def test_profile_is_frozen() -> None:
    p = _profile()
    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError on frozen model
        p.device_id = "x"  # type: ignore[misc]


def test_simulated_profile_cannot_carry_measurements() -> None:
    """I-7: a simulated profile with numbers in `measured` would be a fabricated measurement."""
    with pytest.raises(UkiError):
        _profile(source="simulated", tps={"qwen3-0.6b": 300.0}, sustained=None)
    with pytest.raises(UkiError):
        _profile(source="simulated", tps={}, sustained=0.7)


def test_shipped_sim_profiles_load_and_are_unmeasured() -> None:
    files = sorted(CONFIGS.glob("sim-*.yaml"))
    assert len(files) == 5  # D1–D4 slots of 9.1 plus D5, the 4 GB emulator profile (ADR-0026)
    for f in files:
        p = load_profile(f)
        assert p.source == "simulated"
        assert all(v is None for v in p.measured.train_tps.values())


def test_load_profile_rejects_non_mapping(tmp_path: Path) -> None:
    f = tmp_path / "x.yaml"
    f.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(UkiError):
        load_profile(f)


# --- ladder memory formula (same as Stage 1 M1 budget run 20261208-167125b-7afa1a) ----------------------------------
@pytest.mark.parametrize(("name", "expected"), [("qwen3-0.6b", 1.13), ("qwen3-1.7b", 2.02), ("qwen3-4b", 3.63)])
def test_train_memory_matches_stage1_budget(name: str, expected: float) -> None:
    step = next(s for s in QWEN3_LADDER if s.name == name)
    assert train_memory_gb(step, seq=512) == pytest.approx(expected, abs=0.01)


def test_shorter_seq_needs_less_memory() -> None:
    for s in QWEN3_LADDER:
        assert train_memory_gb(s, 256) < train_memory_gb(s, 512)
        assert infer_memory_gb(s) < train_memory_gb(s, 512) + 1.0


# --- C2 golden plans --------------------------------------------------------------------------------------------------
W = NightWindow()


def test_window_usable_train_seconds() -> None:
    assert W.train_seconds == 270 * 60


def test_window_rejects_overbooked() -> None:
    with pytest.raises(ValueError):
        NightWindow(window_min=60, prep_min=30, guard_min=30, finalize_min=10, reserve_min=20)


def test_golden_flagship_picks_largest_fitting_step() -> None:
    p = _profile(budget=4.5, tps={"qwen3-4b": 40.0, "qwen3-1.7b": 90.0, "qwen3-0.6b": 250.0}, sustained=0.8)
    plan = solve(p, QWEN3_LADDER, W, duty=0.6, min_tokens=100_000, companion_available=False)
    assert (plan.mode, plan.step, plan.seq) == ("train_local", "qwen3-4b", 512)
    assert plan.tokens_per_night == int(40.0 * 0.8 * 0.6 * 16200)


def test_golden_slow_large_step_falls_to_smaller() -> None:
    p = _profile(budget=4.5, tps={"qwen3-4b": 5.0, "qwen3-1.7b": 90.0}, sustained=0.8)
    plan = solve(p, QWEN3_LADDER, W, duty=0.6, min_tokens=100_000, companion_available=False)
    assert (plan.mode, plan.step) == ("train_local", "qwen3-1.7b")
    assert "qwen3-4b:tokens" in plan.rejected


def test_golden_shorter_seq_rescues_tight_memory() -> None:
    budget = train_memory_gb(QWEN3_LADDER[0], 256) / 0.85 + 0.001  # 4B fits only at seq 256
    p = _profile(budget=budget, tps={"qwen3-4b": 60.0}, sustained=1.0)
    plan = solve(p, QWEN3_LADDER, W, duty=1.0, min_tokens=1, companion_available=False)
    assert (plan.step, plan.seq) == ("qwen3-4b", 256)


# --- C4 unmeasured => conservative ------------------------------------------------------------------------------------
def test_unmeasured_tps_never_trains_locally() -> None:
    p = _profile(budget=8.0, tps={}, sustained=None)
    plan = solve(p, QWEN3_LADDER, W, duty=0.6, min_tokens=1, companion_available=False)
    assert plan.mode == "rag_skills_only"
    assert plan.tokens_per_night == 0


def test_unmeasured_sustained_ratio_uses_conservative_default() -> None:
    p = _profile(budget=8.0, tps={"qwen3-0.6b": 100.0}, sustained=None)
    plan = solve(p, QWEN3_LADDER, W, duty=1.0, min_tokens=1, companion_available=False)
    assert plan.tokens_per_night == int(100.0 * 0.5 * 1.0 * 16200)


def test_unmeasured_budget_uses_quarter_of_ram() -> None:
    p = _profile(ram=6.0, budget=None, tps={"qwen3-4b": 999.0, "qwen3-0.6b": 999.0}, sustained=1.0)
    plan = solve(p, QWEN3_LADDER, W, duty=1.0, min_tokens=1, companion_available=False)
    assert plan.step == "qwen3-0.6b"  # 1.5 GB * 0.85 fits only 0.6B


# --- C5 boundary --------------------------------------------------------------------------------------------------------
def test_memory_boundary_is_inclusive() -> None:
    step = QWEN3_LADDER[-1]
    exact = train_memory_gb(step, 256) / 0.85
    tps = {step.name: 100.0}
    fit = solve(_profile(budget=exact, tps=tps, sustained=1.0), (step,), W, 1.0, 1, False)
    assert fit.mode == "train_local"
    miss = solve(_profile(budget=exact - 1e-6, tps=tps, sustained=1.0), (step,), W, 1.0, 1, False)
    assert miss.mode != "train_local"


def test_zero_tps_is_not_a_plan() -> None:
    p = _profile(budget=8.0, tps={"qwen3-0.6b": 0.0}, sustained=1.0)
    assert solve(p, QWEN3_LADDER, W, 1.0, 1, False).mode == "rag_skills_only"


# --- C6 fallback ladder ----------------------------------------------------------------------------------------------
def test_companion_when_local_impossible() -> None:
    p = _profile(budget=0.5, tps={"qwen3-0.6b": 100.0}, sustained=1.0)
    assert solve(p, QWEN3_LADDER, W, 1.0, 1, companion_available=True).mode == "companion"
    assert solve(p, QWEN3_LADDER, W, 1.0, 1, companion_available=False).mode == "rag_skills_only"


def test_invalid_duty_rejected() -> None:
    with pytest.raises(ValueError):
        solve(_profile(), QWEN3_LADDER, W, duty=0.0, min_tokens=1, companion_available=False)


# --- C3 property: monotonicity ------------------------------------------------------------------------------------------
_ORDER = {s.name: i for i, s in enumerate(reversed(QWEN3_LADDER))}  # bigger step => bigger index


def _rank(plan_step: str | None) -> int:
    return -1 if plan_step is None else _ORDER[plan_step]


@settings(max_examples=200, deadline=None)
@given(b1=st.floats(0.2, 8.0), extra=st.floats(0.0, 4.0), tps=st.floats(1.0, 500.0))
def test_more_ram_never_smaller_step(b1: float, extra: float, tps: float) -> None:
    rates = {s.name: tps for s in QWEN3_LADDER}
    lo = solve(_profile(budget=b1, tps=rates, sustained=1.0), QWEN3_LADDER, W, 0.6, 100_000, False)
    hi = solve(_profile(budget=b1 + extra, tps=rates, sustained=1.0), QWEN3_LADDER, W, 0.6, 100_000, False)
    assert _rank(hi.step) >= _rank(lo.step)


@settings(max_examples=200, deadline=None)
@given(t1=st.floats(0.1, 300.0), k=st.floats(1.0, 3.0))
def test_faster_device_never_fewer_tokens_on_same_step(t1: float, k: float) -> None:
    step = QWEN3_LADDER[-1]
    a = solve(_profile(budget=8.0, tps={step.name: t1}, sustained=1.0), (step,), W, 0.6, 1, False)
    b = solve(_profile(budget=8.0, tps={step.name: t1 * k}, sustained=1.0), (step,), W, 0.6, 1, False)
    assert b.tokens_per_night >= a.tokens_per_night


def test_model_step_validation() -> None:
    with pytest.raises(ValueError):
        ModelStep("x", params=0, layers=1, hidden=1, intermediate=1, vocab=1, heads=1, kv_heads=1, head_dim=1, rank=1)


# --- GO-NIGHT-MODE (8.5) -----------------------------------------------------------------------------------------------
def _bg(flag):
    raw = _profile(budget=4.0, tps={"qwen3-1.7b": 50.0}, sustained=0.9).model_dump()
    raw["measured"]["background_gpu"] = flag
    return parse_profile(raw)


@pytest.mark.parametrize(("flag", "expected"), [(True, "background"), (False, "night_mode"), (None, "night_mode")])
def test_execution_mode_follows_measured_background_gpu(flag, expected) -> None:
    plan = solve(_bg(flag), QWEN3_LADDER, W, 0.6, 1, False)
    assert plan.mode == "train_local" and plan.execution == expected


def test_execution_only_set_for_local_training() -> None:
    assert solve(_profile(budget=8.0, tps={}, sustained=None), QWEN3_LADDER, W, 0.6, 1, True).execution is None


def test_train_tps_is_immutable_and_dumps() -> None:
    p = _profile(tps={"qwen3-0.6b": 1.0})
    with pytest.raises(TypeError):
        p.measured.train_tps["qwen3-0.6b"] = 2.0  # type: ignore[index]
    assert p.model_dump()["measured"]["train_tps"] == {"qwen3-0.6b": 1.0}


def test_simulated_profile_cannot_claim_background_gpu() -> None:
    raw = _profile().model_dump()
    raw.update(source="simulated")
    raw["memory"]["process_budget_gb"] = None
    raw["measured"] = {"train_tps": {}, "sustained_ratio_6h": None, "background_gpu": True}
    with pytest.raises(UkiError):
        parse_profile(raw)


# --- review of 4198ae9 -------------------------------------------------------------------------------------------------
def test_profile_deep_copies_and_pickles() -> None:
    import copy
    import pickle

    p = _profile(tps={"qwen3-0.6b": 1.0})
    for q in (p.model_copy(deep=True), copy.deepcopy(p), pickle.loads(pickle.dumps(p))):
        assert q == p and q.measured.train_tps["qwen3-0.6b"] == 1.0


@pytest.mark.parametrize("flag", [1, 0, "true", "yes"])
def test_background_gpu_must_be_a_real_bool(flag) -> None:
    with pytest.raises(UkiError):
        _bg(flag)


def test_tokens_per_night_do_not_depend_on_float_multiplication_order() -> None:
    """A Swift/Kotlin port may multiply in another order; floor must not flip (90*0.8*0.6*16200 = 699839.99…)."""
    p = _profile(budget=8.0, tps={"qwen3-1.7b": 90.0}, sustained=0.8)
    assert solve(p, QWEN3_LADDER, NightWindow(), 0.6, 1, False).tokens_per_night == 699840



@pytest.mark.parametrize(
    "patch",
    [{"measured": {"train_tps": {"qwen3-0.6b": True}}}, {"measured": {"train_tps": {"qwen3-0.6b": float("nan")}}},
     {"measured": {"train_tps": {"qwen3-0.6b": float("inf")}}}, {"measured": {"sustained_ratio_6h": True}},
     {"memory": {"ram_gb": "8"}}, {"power": {"charge_detect": "yes"}}, {"storage": {"free_gb": float("inf")}},
     {"memory": {"ram_gb": float("nan")}}],
)  # fmt: skip
def test_profile_numbers_are_strict_and_finite(patch) -> None:
    raw = _profile(tps={"qwen3-0.6b": 1.0}).model_dump()
    for section, fields in patch.items():
        for k, v in fields.items():
            if isinstance(v, dict):
                raw[section][k] = {**raw[section][k], **v}
            else:
                raw[section][k] = v
    with pytest.raises(UkiError):
        parse_profile(raw)


def test_train_memory_formula_takes_the_weight_precision() -> None:
    """The M1 formula assumes q4 weights; the phone emulator checks it against fp32/bf16 runs by swapping that term."""
    s = QWEN3_LADDER[-1]
    q4 = train_memory_gb(s, 128)
    assert train_memory_gb(s, 128, weight_bits=4.5) == q4
    assert train_memory_gb(s, 128, weight_bits=32) - q4 == pytest.approx(s.params * (32 - 4.5) / 8 / 1e9)
    with pytest.raises(ValueError):
        train_memory_gb(s, 128, weight_bits=0)
