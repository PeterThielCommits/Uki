"""Golden vectors for device ports (ADR-0009): language-neutral JSON produced by the Python reference.

A Swift/Kotlin port must reproduce every `expect` (floats within 1e-9 relative, everything else exactly).
Regenerate ONLY on an intentional, ADR-backed behaviour change:  python tests/golden/generate.py
tests/unit/test_golden.py fails if the reference drifts from the committed vectors.
"""

from __future__ import annotations

import base64
import hashlib
import json
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from uki.companion.netguard import is_lan_address
from uki.devices.ladder import QWEN3_LADDER, infer_memory_gb, train_memory_gb
from uki.devices.plan import NightWindow, solve
from uki.devices.profile import parse_profile
from uki.eval.guard import SCALES, Decision, GuardMetrics, GuardThresholds, decide
from uki.eval.parity import parity
from uki.runtime.decoding import DecodingConfig, decode, next_token, penalize
from uki.runtime.power import PowerPolicy, PowerSnapshot
from uki.runtime.thermal import ANDROID, IOS, GovernorState, observe
from uki.sdk import Bridge, DeviceConfig

OUT = Path(__file__).resolve().parent
HMAC_KEY_HEX = "00" * 16 + "ff" * 16  # test key, never used outside goldens


def _profile(budget: float | None, tps: dict[str, float], sustained: float | None, ram: float = 8.0,
             bg: bool | None = None) -> dict[str, Any]:  # fmt: skip
    return {"device_id": "golden", "source": "measured", "os": {"name": "android", "version": "15"},
            "memory": {"ram_gb": ram, "process_budget_gb": budget}, "storage": {"free_gb": 20.0},
            "thermal": {"api": "android_thermal_status", "headroom_api": True},
            "power": {"charge_detect": True, "idle_detect": True}, "backends": ["ggml_cpu"],
            "measured": {"train_tps": tps, "sustained_ratio_6h": sustained, "background_gpu": bg}}  # fmt: skip


PLAN_CASES = [
    ("flagship", _profile(4.5, {"qwen3-4b": 40.0, "qwen3-1.7b": 90.0, "qwen3-0.6b": 250.0}, 0.8), 0.6, 100_000, False),
    ("slow_4b", _profile(4.5, {"qwen3-4b": 5.0, "qwen3-1.7b": 90.0}, 0.8), 0.6, 100_000, False),
    ("seq256_rescue", _profile(3.98, {"qwen3-4b": 60.0}, 1.0), 1.0, 1, False),
    ("unmeasured", _profile(8.0, {}, None), 0.6, 1, False),
    ("unmeasured_budget", _profile(None, {"qwen3-4b": 999.0, "qwen3-0.6b": 999.0}, 1.0, ram=6.0), 1.0, 1, False),
    ("weak_companion", _profile(0.5, {"qwen3-0.6b": 100.0}, 1.0), 1.0, 1, True),
    ("weak_alone", _profile(0.5, {"qwen3-0.6b": 100.0}, 1.0), 1.0, 1, False),
    ("zero_tps", _profile(8.0, {"qwen3-0.6b": 0.0}, 1.0), 1.0, 1, False),
    ("background_gpu", _profile(4.0, {"qwen3-1.7b": 50.0}, 0.9, bg=True), 0.6, 100_000, False),
    ("night_mode_no_bg_gpu", _profile(4.0, {"qwen3-1.7b": 50.0}, 0.9, bg=False), 0.6, 100_000, False),
]


def plans() -> list[dict[str, Any]]:
    out = []
    for name, raw, duty, min_tok, comp in PLAN_CASES:
        p = parse_profile(raw)
        plan = solve(p, QWEN3_LADDER, NightWindow(), duty, min_tok, comp)
        out.append({"name": name, "profile": raw, "duty": duty, "min_tokens": min_tok, "companion_available": comp,
                    "window": asdict(NightWindow()), "tokens_rule": "floor(tps * sustained * duty * train_seconds + 1e-6)",
                    "train_mem_gb_rule": "round half to even, 3 decimals",
                    "expect": asdict(plan)})  # fmt: skip
    return out


def memory() -> list[dict[str, Any]]:
    return [{"step": asdict(s), "seq": seq, "expect": {"train_gb": train_memory_gb(s, seq), "infer_gb_4k": infer_memory_gb(s),
             "lora_params": s.lora_params}} for s in QWEN3_LADDER for seq in (512, 256)]  # fmt: skip


IOS_TRACE = [(0, "nominal", None), (30, "fair", None), (60, "serious", None), (90, "nominal", None),
             (150, "nominal", None), (210, "nominal", None), (240, "critical", None), (300, "nominal", None),
             (600, "nominal", None), (900, "nominal", None), (930, "serious", None), (960, "weird_state", None)]  # fmt: skip
ANDROID_TRACE = [(0, "none", 0.2), (30, "none", 0.95), (60, "moderate", 0.8), (90, "severe", 1.1),
                 (120, "light", 0.5), (250, "light", 0.5), (280, "none", 0.3), (310, "emergency", None),
                 (400, "none", None), (1000, "none", None), (1030, "none", None)]  # fmt: skip


# ADR-0014: 60 s budget pause, run ends at 150 s (R = 150 -> budget 60 x 300 / 150 = 120, capped at x2 = 120)
IOS_BUDGET_TRACE = [(t, "serious", None) for t in range(0, 150, 30)] + [
    (t, "nominal", None) for t in range(150, 1200, 30)
]
IOS_BUDGET_TRACE += [(t, "serious", None) for t in range(1200, 1350, 30)]


# uncapped and floor paths: budget 300 s, run R = 570 (last hot reading 540, first cool 570) -> 300 x 300 / 570 = 157.894...; then R = 1530 -> floor 60
IOS_BUDGET_UNCAPPED_CFG = {"max_hot_run_s": 300.0}  # everything else as IOS (target 300, floor 60, break 300)
IOS_BUDGET_UNCAPPED_TRACE = [(t, "serious", None) for t in range(0, 570, 30)]
IOS_BUDGET_UNCAPPED_TRACE += [(t, "nominal", None) for t in range(570, 1500, 30)]
IOS_BUDGET_UNCAPPED_TRACE += [(t, "serious", None) for t in range(1500, 3030, 30)]
IOS_BUDGET_UNCAPPED_TRACE += [(t, "nominal", None) for t in range(3030, 3600, 30)]


# Z-aware battery guard (Android, guard 40.5, stop 41.0, readings on the 0.1 °C grid a device reports): hot duty at
# the guard, pause + checkpoint at the stop, held through 40.9 / 41.0, resume only 120 s after the first reading below
ANDROID_BATTERY_TRACE = [(0, "none", None, 38.0), (30, "none", None, 40.4), (60, "none", None, 40.5),
                         (90, "light", None, 41.0), (120, "light", None, 40.9), (150, "light", None, 41.0),
                         (180, "none", None, 40.4), (210, "none", None, 40.3), (270, "none", None, 40.2),
                         (300, "none", None, 40.1), (330, "none", None, "nan")]  # "nan": unreadable sensor (JSON has no NaN)  # fmt: skip
# cautious window boundary: warm from 0; 299 s used -> still cautious, 300 s used -> released (`<`, not `<=`)
IOS_CAUTIOUS_TRACE = [(0, "fair", None), (299, "fair", None), (300, "fair", None)]
# dip guard boundary (budget 300 s): a dip at exactly run length 300 s extends the hold to the 300 s break
IOS_DIPGUARD_CFG = {"max_hot_run_s": 300.0, "cautious_first_run_s": None}
IOS_DIPGUARD_TRACE = [(0, "serious", None), (299, "fair", None), (300, "fair", None), (420, "fair", None),
                      (600, "fair", None)]  # fmt: skip
# two 30 s warm blips + the 120 s hysteresis hold spend only 60 s of the cautious window (re-review M-a)
IOS_BLIP_TRACE = [(0, "nominal", None), (30, "fair", None), (60, "nominal", None), (180, "nominal", None),
                  (1000, "fair", None), (1030, "nominal", None), (1200, "nominal", None), (3600, "fair", None),
                  (3630, "fair", None)]  # fmt: skip
# carried budget: the night starts at 120 s and stays cautious (review H1)
IOS_CARRY_BUDGET_S = 120.0
IOS_CARRY_TRACE = [(0, "fair", None), (30, "serious", None), (150, "serious", None), (180, "nominal", None)]


def governor(cfg: Any, trace: list[tuple[Any, ...]], carried_budget_s: float | None = None) -> list[dict[str, Any]]:
    gs = GovernorState.start(cfg, trace[0][1], float(trace[0][0]), carried_budget_s)
    out = []
    for t, rep, head, *rest in trace:
        batt = rest[0] if rest else None
        gs, d = observe(cfg, gs, rep, head, float(t), float(batt) if batt is not None else None)
        out.append({"t": t, "reported": rep, "headroom": head, "battery_temp_c": batt,
                    "carried_budget_s": carried_budget_s,
                    "expect": {"duty": d.duty, "save_checkpoint": d.save_checkpoint, "replan": d.replan,
                               "held_state": gs.state, "paused": gs.paused, "serious_events": gs.serious_events,
                               "budget_s": gs.budget(cfg), "calibrated": gs.calibrated,
                               "warm_used_s": gs.warm_used_s, "battery_paused": gs.battery_paused}})  # fmt: skip
    return out


def power() -> list[dict[str, Any]]:
    base = {"charging": True, "user_idle": True, "battery_pct": 55.0, "low_power_mode": False, "free_storage_gb": 10.0,
            "in_window": True, "cancelled": False, "os_expiring": False}  # fmt: skip
    changes = [{}, {"charging": False}, {"user_idle": False}, {"battery_pct": 29.9}, {"battery_pct": 30.0},
               {"low_power_mode": True}, {"free_storage_gb": 1.99}, {"in_window": False}, {"cancelled": True},
               {"os_expiring": True}, {"charging": False, "user_idle": False, "battery_pct": 5.0}]  # fmt: skip
    pol = PowerPolicy()
    return [{"snapshot": {**base, **c}, "policy": asdict(pol),
             "expect": (lambda r: None if r is None else r.value)(pol.check(PowerSnapshot(**{**base, **c})))} for c in changes]  # fmt: skip


IPS = ["10.1.2.3", "172.16.0.9", "172.32.0.1", "192.168.1.20", "169.254.3.4", "169.254.169.254", "169.254.0.5",
       "100.64.0.1", "127.0.0.1", "8.8.8.8", "fe80::1", "fd12:3456::1", "fc00::1", "::1", "::ffff:192.168.0.5",
       "::ffff:8.8.8.8", "2002:c0a8:0101::1", "64:ff9b::c0a8:0101", "224.0.0.251", "ff02::fb", "",
       "192.168.1.1/24", "fe80::1%eth0", "0177.0.0.1"]  # fmt: skip


def parity_cases() -> list[dict[str, Any]]:
    g = np.random.default_rng(7)
    out = []
    for shape, scale in (((4, 5), 1.0), ((3, 8), 5.0), ((2, 3), 50.0)):
        a = g.standard_normal(shape) * scale
        b = a + g.standard_normal(shape) * 0.3
        s = parity(a, b)
        out.append({"a": a.tolist(), "b": b.tolist(), "expect": {"mean_kl": s.mean_kl, "p95_kl": s.p95_kl,
                    "max_kl": s.max_kl, "top1": s.top1_agreement, "n": s.n_positions},
                    "quantile_method": "linear"})  # numpy default (Hyndman-Fan type 7) for p95  # fmt: skip
    return out


def _metrics(m: GuardMetrics) -> dict[str, Any]:
    return {
        f: dict(getattr(m, f)) if f == "sub_deltas_pp" else getattr(m, f) for f in GuardMetrics.__dataclass_fields__
    }


# every metric measured and clean (GuardMetrics has no "perfect" defaults any more: unmeasured = rollback, review 3)
_CLEAN_MEASURED: dict[str, Any] = {"general_delta_pp": 0.0, "sub_deltas_pp": {}, "personal_nll_delta": 0.0,
                                   "noise_nll": 0.0, "probes_leak": 0, "json_validity": 1.0, "adapter_valid": True,
                                   "distinct_ratio": None}  # fmt: skip


def guard_cases() -> list[dict[str, Any]]:
    cases = {"clean": {1.0: {}}, "general_soft": {1.0: {"general_delta_pp": -2.0}, 0.75: {"general_delta_pp": -0.5}},
             "leak_full": {1.0: {"probes_leak": 1}, 0.75: {}}, "json_drop": {1.0: {"json_validity": 0.9}, 0.75: {"json_validity": 0.9},
             0.5: {"json_validity": 0.9}}, "personal_worse": {1.0: {"personal_nll_delta": 0.2, "noise_nll": 0.05}},
             # ADR-0025: optional variety check, on only where the case sets min_distinct_ratio
             "variety_collapse": {1.0: {"distinct_ratio": 0.3}, 0.75: {"distinct_ratio": 0.46}, 0.5: {"distinct_ratio": 1.0}},
             "variety_unmeasured": {1.0: {}}}  # fmt: skip
    case_th = {"variety_collapse": GuardThresholds(min_distinct_ratio=0.5),
               "variety_unmeasured": GuardThresholds(min_distinct_ratio=0.5)}  # fmt: skip
    out = []
    for name, per_scale in cases.items():
        th = case_th.get(name, GuardThresholds())
        # every scale gets its metrics written out in full: a port must not guess defaults or fallbacks
        full = {
            sc: _metrics(GuardMetrics(**{**_CLEAN_MEASURED, **per_scale.get(sc, per_scale[1.0])}))
            for sc in SCALES
        }

        def ev(s: float, full: dict[float, dict[str, Any]] = full) -> GuardMetrics:
            return GuardMetrics(**full[s])

        d: Decision = decide(ev, prev_json_validity=0.99, th=th)
        out.append({"name": name, "scales": list(SCALES), "metrics_by_scale": [full[sc] for sc in SCALES],
                    "prev_json_validity": 0.99,
                    "thresholds": asdict(th), "expect": {"decision": d.decision, "scale": d.scale,
                                                         "reason": d.reason.value if d.reason else None}})  # fmt: skip
    return out


def crypto() -> dict[str, Any]:
    import hmac

    key = bytes.fromhex(HMAC_KEY_HEX)
    header = b'{"adapter_id":"ad_1"}'
    weights = bytes(range(256))
    adapter_mac = hmac.new(key, b"uki-adapter-v1\x00" + header + b"\x00" + hashlib.sha256(weights).digest(),
                           hashlib.sha256).hexdigest()  # fmt: skip
    body = '[{"id":"ad_1","scale":0.75}]'
    ptr_mac = hmac.new(key, b"uki-ptr-v1\x00" + body.encode(), hashlib.sha256).hexdigest()
    return {"key_hex": HMAC_KEY_HEX, "adapter": {"header_bytes_utf8": header.decode(), "weights_hex": weights.hex(),
            "expect_mac_hex": adapter_mac}, "pointer": {"body": body, "expect_mac_hex": ptr_mac},
            "checkpoint_manifest": {"file_bytes_hex": weights.hex(), "expect": "sha256:" + hashlib.sha256(weights).hexdigest()}}  # fmt: skip


def soak_chain() -> dict[str, Any]:
    """ADR-0015 test vector: fixed-format lines, SHA-256 chain, HMAC over head + outcome line (test key only)."""
    from uki.runtime.soaklog import SoakRecorder, meta_line, outcome_line, sample_line

    meta = {
        "protocol": "9.2-v1",
        "device_id": "d1-iphone-flagship",
        "os": "ios",
        "os_version": "26.1",
        "night_index": 2,
        "model_step": "qwen3-1.7b",
        "campaign_id": "golden-campaign",
        "started_at": "2026-01-01T22:00:00Z",
        "ambient_c": 22.5,
        "synthetic": False,
        "planned_tokens": 100000,
    }
    samples = [
        {
            "t_s": 0,
            "tokens_per_s": 41.25,
            "thermal_state": "nominal",
            "thermal_headroom": None,
            "battery_temp_c": None,
            "battery_pct": 81.0,
            "charging": True,
            "rss_mb": 2048.5,
        },
        {
            "t_s": 30.0,
            "tokens_per_s": 40.1234567,
            "thermal_state": "fair",
            "battery_pct": 81.25,
            "charging": True,
            "rss_mb": 2050.0,
        },
        {
            "t_s": 60.5,
            "tokens_per_s": 0.0,
            "thermal_state": "serious",
            "thermal_headroom": 0.95,
            "battery_temp_c": 36.75,
            "battery_pct": 81.5,
            "charging": False,
            "rss_mb": 2050.0,
        },
    ]
    outcome = {"completed": True, "duration_min": 1.5, "tokens_trained": 2437, "abort_reason": None}
    rec = SoakRecorder.start(meta, key_id="golden", key=bytes.fromhex(HMAC_KEY_HEX))
    for smp in samples:
        rec = rec.add(smp)
    night = rec.finish(outcome)
    return {"key_hex": HMAC_KEY_HEX, "meta": meta, "samples": samples, "outcome": outcome,
            "expect": {"meta_line": meta_line(meta), "sample_lines": [sample_line(x) for x in samples],
                       "outcome_line": outcome_line(outcome), "integrity": night["integrity"]}}  # fmt: skip


SDK_NOTES = (
    ("план.md", "# План на неделю\nВо вторник встреча с куратором в 15:00, принести отчёт по физике.\n"),
    ("жазба.txt", "Ертең таңертең кітапханаға барамын. Математикадан үй тапсырмасы: 12-есеп.\n"),
    ("secret.txt", "Пароль от почты: qwerty12345, код из смс 4821\n"),
)
SDK_SALT = b"golden-sdk-salt-0123"


def sdk_bridge() -> list[dict[str, Any]]:
    """Request/response pairs a device port of the SDK bridge must reproduce (fresh device root each run)."""
    files = [{"name": n, "data_b64": base64.b64encode(t.encode()).decode()} for n, t in SDK_NOTES]
    reqs = [
        {"v": 1, "id": "1", "method": "status", "params": {}},
        {"v": 1, "id": "2", "method": "import", "params": {"files": files}},
        {"v": 1, "id": "3", "method": "ask", "params": {"query": "когда встреча с куратором", "k": 2}},
        {"v": 1, "id": "4", "method": "ask", "params": {"query": "kitaphana", "k": 2}},
        {"v": 1, "id": "5", "method": "ask", "params": {"query": "пароль от почты", "k": 2}},
        {"v": 1, "id": "5a", "method": "context", "params": {
            "query": "когда встреча с куратором", "k": 2, "window": 1024, "system": "Ты Uki.",
            "history": [{"role": "user", "text": "привет"}, {"role": "assistant", "text": "Сәлем! Чем помочь?"}]}},
        {"v": 1, "id": "5b", "method": "context", "params": {"query": "когда встреча с куратором", "window": 512}},
        {"v": 1, "id": "6", "method": "forget", "params": {}},
        {"v": 1, "id": "7", "method": "forget", "params": {"confirm": "forget-all"}},
        {"v": 1, "id": "8", "method": "status", "params": {}},
    ]
    with tempfile.TemporaryDirectory() as td:
        br = Bridge(DeviceConfig(Path(td), None, SDK_SALT))
        return [{"request": r, "expect": json.loads(br.handle(json.dumps(r, ensure_ascii=False)))} for r in reqs]


# A toy bigram model for the decoding vectors: the scores of the next token depend on the last id only.
# Ids 0..4 are words, 5 ends the turn. Plain greedy goes 1, 0, 1, 0, ... forever; the penalty lets it finish.
DEC_BIGRAM = [
    [0.0, 3.0, 1.0, -0.5, 0.25, 2.5],
    [3.0, 0.0, 2.75, -1.0, 0.5, 2.8],
    [-2.0, 1.5, 0.0, 2.0, -0.25, 1.0],
    [2.25, -3.0, 0.5, 0.0, 2.0, 2.1],
    [1.0, 1.0, 1.0, 1.0, 1.0, 0.75],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]
DEC_END = 5


def decoding() -> dict[str, Any]:
    """ADR-0029: the repetition penalty and greedy choice a port must reproduce, rule by rule."""
    pen_cases = [
        ("positive_divided_negative_multiplied", [2.0, -2.0, 0.5, -0.5, 1.0], [0, 1, 2, 3], 1.15),
        ("zero_stays_zero_unseen_untouched", [0.0, 4.0, -4.0], [0], 1.15),
        ("repeated_id_penalized_once", [3.0, 3.0, 3.0], [1, 1, 1, 1], 1.5),
        ("penalty_one_is_identity", [1.0, -1.0, 0.0], [0, 1, 2], 1.0),
        ("max_penalty", [-1.0, 1.0], [0, 1], 2.0),
    ]
    choose = [
        ("penalty_flips_the_choice", [3.0, 2.8, 0.0], [0], 1.15),
        ("tie_goes_to_lowest_id", [1.0, 2.0, 2.0, 2.0], [], 1.15),
        ("tie_after_penalty_lowest_id", [2.5, 2.0, -5.0], [0], 1.25),  # 2.5 / 1.25 == 2.0 exactly in float32 too
        ("negative_scores_pushed_further_down", [-1.0, -1.1, -3.0], [0], 1.15),
    ]
    step = lambda ids: DEC_BIGRAM[ids[-1]]  # noqa: E731
    d = DecodingConfig()
    # (name, prompt, penalty, cap, loop_repeats, loop_min_span); ADR-0041 loop stop
    runs = [("plain_greedy_loops_to_the_cap", [0], 1.0, 8, d.loop_repeats, d.loop_min_span),
            ("penalty_ends_the_turn", [0], 1.15, 8, d.loop_repeats, d.loop_min_span),
            ("penalty_from_another_prompt", [2, 3], 1.15, 8, d.loop_repeats, d.loop_min_span),
            ("too_mild_penalty_still_loops", [4], 1.05, 12, d.loop_repeats, d.loop_min_span),
            ("loop_stop_keeps_one_cycle", [0], 1.0, 40, 4, 8),
            ("loop_stop_off_runs_to_the_cap", [0], 1.0, 40, 0, 8),
            ("default_loop_stop_cuts_mild_penalty", [4], 1.05, 64, d.loop_repeats, d.loop_min_span),
            ("min_span_waits_for_more_copies", [0], 1.0, 40, 2, 12)]  # fmt: skip
    out_runs = []
    for name, prompt, p, cap, reps, span in runs:
        cfg = DecodingConfig(max_new_tokens=cap, repetition_penalty=p, loop_repeats=reps, loop_min_span=span)
        r = decode(step, prompt, [DEC_END], cfg)
        out_runs.append({"name": name, "prompt": prompt, "repetition_penalty": p, "max_new_tokens": cap,
                         "loop_repeats": reps, "loop_min_span": span,
                         "expect": {"tokens": list(r.tokens), "stopped": r.stopped, "looped": r.looped}})  # fmt: skip
    return {
        "rule": "for each distinct id in context (prompt + generated): score<0 -> score*penalty, else score/penalty; "
        "next = argmax, lowest id on a tie; stop before emitting an end id; at most max_new_tokens ids",
        "loop_rule": "after appending an id: for period p = 1..min(64, n // loop_repeats) (n = generated ids), "
        "span = max(loop_repeats*p, loop_min_span); if span <= n and every generated id in the last span-p positions "
        "equals the id p places before it, stop and keep the first n-span+p ids (looped); loop_repeats 0 = off",
        "port_tolerance": "penalized scores: relative 1e-6 (float32); chosen ids and runs: exact",
        "default": DecodingConfig().as_dict(),
        "penalize": [{"name": n, "scores": s, "context": c, "penalty": p, "expect": penalize(s, c, p)}
                     for n, s, c, p in pen_cases],
        "next_token": [{"name": n, "scores": s, "context": c, "penalty": p, "expect": next_token(s, c, p)}
                       for n, s, c, p in choose],
        "bigram": DEC_BIGRAM, "end_id": DEC_END, "decode": out_runs,
    }  # fmt: skip


def build() -> dict[str, Any]:
    return {"plan_solver.json": plans(), "ladder_memory.json": memory(),
            "governor_ios.json": governor(IOS, IOS_TRACE), "governor_android.json": governor(ANDROID, ANDROID_TRACE),
            "governor_ios_budget.json": governor(IOS, IOS_BUDGET_TRACE),
            "governor_android_battery.json": governor(ANDROID, ANDROID_BATTERY_TRACE),
            "governor_ios_cautious.json": governor(IOS, IOS_CAUTIOUS_TRACE),
            "governor_ios_blips.json": governor(IOS, IOS_BLIP_TRACE),
            "governor_ios_dipguard.json": governor(replace(IOS, **IOS_DIPGUARD_CFG), IOS_DIPGUARD_TRACE),
            "governor_ios_carry.json": governor(IOS, IOS_CARRY_TRACE, IOS_CARRY_BUDGET_S),
            "governor_ios_budget_uncapped.json": governor(replace(IOS, **IOS_BUDGET_UNCAPPED_CFG), IOS_BUDGET_UNCAPPED_TRACE),
            "power_policy.json": power(), "netguard.json": [{"ip": ip, "expect": is_lan_address(ip)} for ip in IPS],
            "parity.json": parity_cases(), "soak_chain.json": soak_chain(), "guard_decide.json": guard_cases(), "crypto.json": crypto(),
            "sdk_bridge.json": sdk_bridge(), "decoding.json": decoding()}  # fmt: skip


def main() -> None:
    for name, data in build().items():
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
