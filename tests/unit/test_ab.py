import json

import pytest

from uki.eval.ab import ABConfig, PairScheduler, analyze, build_session


def test_session_has_20_pairs_with_controls_and_attention() -> None:
    items = [
        {
            "prompt_id": f"p{i}",
            "kind": "style" if i < 10 else "knowledge",
            "lang": "ru",
            "tuned": f"T{i}",
            "base": f"B{i}",
        }
        for i in range(17)
    ]
    s = build_session("r01", items, ABConfig(seed=42))
    assert len(s.pairs) == 20
    controls = [p for p in s.pairs if p.control_of]
    assert len(controls) >= 2
    assert sum(p.attention for p in s.pairs) >= 1
    by_id = {p.pair_id: p for p in s.pairs}
    for c in controls:
        orig = by_id[c.control_of]
        assert orig.left == c.right and orig.right == c.left  # swapped


def test_blinding_log_separate_from_respondent_view() -> None:
    items = [
        {"prompt_id": f"p{i}", "kind": "style", "lang": "kk", "tuned": f"T{i}", "base": f"B{i}"} for i in range(17)
    ]
    s = build_session("r01", items, ABConfig(seed=7))
    view = json.dumps(s.respondent_view(), ensure_ascii=False)
    assert "tuned" not in view and "base" not in view and "left_is_tuned" not in view
    assert all(p.left_is_tuned in (True, False) for p in s.pairs if not p.attention)


def test_assignment_deterministic_and_balanced() -> None:
    items = [
        {"prompt_id": f"p{i}", "kind": "style", "lang": "ru", "tuned": f"T{i}", "base": f"B{i}"} for i in range(17)
    ]
    a = build_session("r01", items, ABConfig(seed=1)).blinding_log()
    b = build_session("r01", items, ABConfig(seed=1)).blinding_log()
    assert a == b
    left = sum(a.values())
    assert 5 <= left <= 15


def _responses(session, picks_tuned_prob_fn):
    out = {}
    for p in session.pairs:
        if p.attention:
            out[p.pair_id] = (
                p.expected_side if picks_tuned_prob_fn(p) else ("left" if p.expected_side == "right" else "right")
            )
            continue
        want_tuned = picks_tuned_prob_fn(p)
        out[p.pair_id] = "left" if (want_tuned == p.left_is_tuned) else "right"
    return out


def test_analysis_pass_and_fail_by_fixed_threshold() -> None:
    items = [
        {"prompt_id": f"p{i}", "kind": "style", "lang": "ru", "tuned": f"T{i}", "base": f"B{i}"} for i in range(17)
    ]
    sessions = {f"r{i:02d}": build_session(f"r{i:02d}", items, ABConfig(seed=i)) for i in range(10)}
    always = {r: _responses(s, lambda p: True) for r, s in sessions.items()}
    res = analyze(sessions, always, ABConfig(seed=42, bootstrap=2000))
    assert res.point == 1.0 and res.decision == "PASS" and res.n_respondents == 10
    never = {r: _responses(s, lambda p: False) for r, s in sessions.items()}
    # fails attention checks -> everyone excluded -> cannot pass
    res2 = analyze(sessions, never, ABConfig(seed=42, bootstrap=2000))
    assert res2.decision == "FAIL"


def test_attention_failure_excludes_respondent_whole() -> None:
    items = [
        {"prompt_id": f"p{i}", "kind": "style", "lang": "ru", "tuned": f"T{i}", "base": f"B{i}"} for i in range(17)
    ]
    sessions = {f"r{i:02d}": build_session(f"r{i:02d}", items, ABConfig(seed=i)) for i in range(10)}
    resp = {r: _responses(s, lambda p: True) for r, s in sessions.items()}
    bad = sessions["r00"]
    att = next(p for p in bad.pairs if p.attention)
    resp["r00"][att.pair_id] = "right" if resp["r00"][att.pair_id] == "left" else "left"
    res = analyze(sessions, resp, ABConfig(seed=42, bootstrap=1000))
    assert "r00" in res.excluded and res.n_respondents == 9


def test_threshold_is_exactly_point_seventy() -> None:
    from uki.eval.ab import decide_gate1

    assert decide_gate1(0.70) == "PASS" and decide_gate1(0.6999) == "FAIL"


def test_wilson_reference() -> None:
    from uki.eval.stats import wilson

    lo, hi = wilson(140, 200)
    assert lo == pytest.approx(0.633, abs=1e-3) and hi == pytest.approx(0.759, abs=1e-3)


def test_pair_scheduler_between_versions() -> None:
    sch = PairScheduler(seed=3)
    pair = sch.next_pair("adapter_v7", "adapter_v6", "prompt-1", "A", "B")
    assert {pair.left, pair.right} == {"A", "B"}
    assert sch.next_pair("adapter_v7", "adapter_v6", "prompt-1", "A", "B").left == pair.left  # deterministic
