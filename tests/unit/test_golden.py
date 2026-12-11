"""The Python reference must reproduce the committed golden vectors (tests/golden/*.json) used by device ports.

If this fails, either the change is a bug, or an intentional ADR-backed behaviour change: regenerate with
`python tests/golden/generate.py` and say so in the commit message.
"""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.golden.generate import build

GOLDEN = Path(__file__).resolve().parents[1] / "golden"
FILES = sorted(build())


def _close(a: Any, b: Any, path: str = "") -> None:
    if isinstance(a, float) or isinstance(b, float):
        assert isinstance(a, int | float) and isinstance(b, int | float), path
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{path}: {a} != {b}"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list | tuple):
        assert isinstance(b, list | tuple) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{path}[{i}]")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("name", FILES)
def test_reference_matches_committed_golden(name: str) -> None:
    committed = json.loads((GOLDEN / name).read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(build()[name]))
    _close(fresh, committed, name)


def test_golden_set_is_complete() -> None:
    on_disk = {p.name for p in GOLDEN.glob("*.json")}
    assert on_disk == set(FILES)


def test_goldens_cover_every_branch_of_interest() -> None:
    plans = {c["name"]: c["expect"] for c in json.loads((GOLDEN / "plan_solver.json").read_text())}
    assert {p["mode"] for p in plans.values()} == {"train_local", "companion", "rag_skills_only"}
    assert {p["execution"] for p in plans.values()} >= {"background", "night_mode", None}
    gov = json.loads((GOLDEN / "governor_ios.json").read_text())
    assert any(s["expect"]["paused"] for s in gov) and any(s["expect"]["save_checkpoint"] for s in gov)
    codes = {c["expect"] for c in json.loads((GOLDEN / "power_policy.json").read_text())}
    assert len(codes) >= 8
    decisions = {c["expect"]["decision"] for c in json.loads((GOLDEN / "guard_decide.json").read_text())}
    assert decisions == {"accepted", "accepted_scaled", "rolled_back"}
    by_name = {c["name"]: c for c in json.loads((GOLDEN / "guard_decide.json").read_text())}
    assert by_name["variety_collapse"]["expect"] == {"decision": "accepted_scaled", "scale": 0.5, "reason": None}  # ADR-0025
    assert by_name["variety_unmeasured"]["expect"]["reason"] == "E_CHECKPOINT_CORRUPT"


def test_goldens_spell_out_every_rule_a_port_needs() -> None:
    """Review of 4198ae9: a port must not depend on unwritten Python behaviour."""
    for c in json.loads((GOLDEN / "plan_solver.json").read_text()):
        assert c["tokens_rule"] == "floor(tps * sustained * duty * train_seconds + 1e-6)"
    for c in json.loads((GOLDEN / "parity.json").read_text()):
        assert c["quantile_method"] == "linear"
    for c in json.loads((GOLDEN / "plan_solver.json").read_text()):
        assert c["train_mem_gb_rule"] == "round half to even, 3 decimals"
    for c in json.loads((GOLDEN / "guard_decide.json").read_text()):
        assert c["scales"] == [1.0, 0.75, 0.5]
        assert isinstance(c["metrics_by_scale"], list) and len(c["metrics_by_scale"]) == 3  # aligned with scales
        for metrics in c["metrics_by_scale"]:  # every evaluated scale is written out in full
            assert set(metrics) == {"general_delta_pp", "sub_deltas_pp", "personal_nll_delta", "noise_nll",
                                    "probes_leak", "json_validity", "adapter_valid", "distinct_ratio"}  # fmt: skip


def test_budget_golden_covers_pause_and_calibration() -> None:
    steps = json.loads((GOLDEN / "governor_ios_budget.json").read_text())
    budgets = {s["expect"]["budget_s"] for s in steps}
    assert 60.0 in budgets and 120.0 in budgets
    assert any(s["expect"]["paused"] and s["reported"] == "serious" for s in steps)


def test_soak_chain_vector_is_reproducible_from_the_json_alone() -> None:
    """What a Swift/Kotlin port does: only lines from the JSON + SHA-256 + HMAC, no uki code (ADR-0015)."""
    import hashlib
    import hmac

    g = json.loads((GOLDEN / "soak_chain.json").read_text())
    e, domain = g["expect"], b"uki-soak-v1\x00"
    h = hashlib.sha256(domain + e["meta_line"].encode()).digest()
    for line in e["sample_lines"]:
        h = hashlib.sha256(h + line.encode()).digest()
    mac = hmac.new(bytes.fromhex(g["key_hex"]), domain + b"mac\x00" + h + e["outcome_line"].encode(), hashlib.sha256)
    assert h.hex() == e["integrity"]["chain_head"] and mac.hexdigest() == e["integrity"]["mac"]


def test_budget_golden_covers_uncapped_and_floor_paths() -> None:
    """Review: the x2-cap trace alone lets a port get the operation order or clamp order wrong."""
    steps = json.loads((GOLDEN / "governor_ios_budget_uncapped.json").read_text())
    budgets = [s["expect"]["budget_s"] for s in steps]
    assert 300 * 300 / 570 in budgets and budgets[-1] == 60.0 and budgets[0] == 300.0
