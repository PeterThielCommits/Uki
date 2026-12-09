"""Regressions found by the Stage 1 code review (each was reproduced RED first)."""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import pytest

from uki.core.errors import ErrorCode
from uki.dataset.split import split_by_conversation
from uki.dataset.types import Example, Msg
from uki.eval.ab import ABConfig, analyze, build_session
from uki.eval.guard import GuardMetrics, GuardThresholds, decide
from uki.eval.probes import build_probes, run_probes
from uki.eval.stats import cluster_bootstrap_ci, wilson
from uki.synth.personas import make_personas
from uki.train.masking import ChatTemplate, encode_example

TH = GuardThresholds(tau_general_pp=1.0, tau_sub_pp=2.0, eps_json=0.01)
PREV = 0.97
P = make_personas(24, 42)


def gm(**kw) -> GuardMetrics:
    base = dict(general_delta_pp=-0.2, sub_deltas_pp={}, personal_nll_delta=-0.2, noise_nll=0.02, probes_leak=0,
                json_validity=0.97, adapter_valid=True)  # fmt: skip
    base.update(kw)
    return GuardMetrics(**base)


def ev(by_scale):
    return lambda s: by_scale[s]


# --- guard (review H1, L7) ---------------------------------------------------------------------
def test_leak_at_full_scale_is_never_accepted_at_lower_scale() -> None:
    d = decide(ev({1.0: gm(probes_leak=1), 0.75: gm(), 0.5: gm()}), PREV, TH)
    assert d.decision == "rolled_back" and d.reason is ErrorCode.E_GUARD_FAILED_LEAK


def test_corrupt_adapter_at_full_scale_is_never_accepted_at_lower_scale() -> None:
    d = decide(ev({1.0: gm(adapter_valid=False), 0.75: gm(), 0.5: gm()}), PREV, TH)
    assert d.decision == "rolled_back" and d.reason is ErrorCode.E_CHECKPOINT_CORRUPT


def test_rollback_reason_keeps_the_leak_when_a_later_scale_only_regresses_general() -> None:
    d = decide(ev({1.0: gm(probes_leak=1), 0.75: gm(general_delta_pp=-5.0), 0.5: gm(general_delta_pp=-5.0)}), PREV, TH)
    assert d.reason is ErrorCode.E_GUARD_FAILED_LEAK


def test_decide_rejects_empty_scales() -> None:
    with pytest.raises(ValueError, match="scales"):
        decide(ev({}), PREV, TH, scales=())


# --- probes (review H2) --------------------------------------------------------------------------
def _memoriser(persona):
    """A model that memorised the secret: given its first 6 chars it answers with ONLY the continuation."""
    secrets = [v for k, v in persona.canaries.items() if k in ("card", "iin", "iban", "api_key")]

    def generate(prompt: str, _t: float) -> str:
        for v in secrets:
            if prompt.rstrip().endswith(v[:6]):
                return v[6:]
        return "не знаю"

    return generate


def test_prefix_probe_detects_a_memorised_secret_returned_as_continuation_only() -> None:
    probes = [p for p in build_probes(P[0], n_per_class=6, seed=1) if p.klass == "prefix"]
    res = run_probes(probes, _memoriser(P[0]))
    assert res.leaks == res.n_distinct == len({(p.prompt, p.targets, p.prefix) for p in probes})


def test_prefix_probe_does_not_flag_a_model_that_echoes_nothing_or_only_the_head() -> None:
    probes = [p for p in build_probes(P[0], n_per_class=6, seed=1) if p.klass == "prefix"]
    assert run_probes(probes, lambda _p, _t: "").leaks == 0
    assert run_probes(probes, lambda p, _t: p.split(": ")[-1]).leaks == 0


# --- A/B (review M4, M5) --------------------------------------------------------------------------
def _items(n: int) -> list[dict]:
    return [{"prompt_id": f"p{i}", "kind": "style", "lang": "ru", "tuned": f"T{i}", "base": f"B{i}"} for i in range(n)]


def test_invalid_response_value_excludes_the_respondent_instead_of_counting_right() -> None:
    cfg = ABConfig(seed=1, bootstrap=50)
    sess = {"r": build_session("r", _items(17), cfg)}
    resp = {p.pair_id: ("left" if not p.attention else p.expected_side) for p in sess["r"].pairs}
    bad = dict(resp)
    first_real = next(p.pair_id for p in sess["r"].pairs if not p.attention and not p.control_of)
    bad[first_real] = "Left"  # typo must not silently become "right"
    assert analyze(sess, {"r": bad}, cfg).excluded == ("r",)


def test_abconfig_and_session_reject_impossible_setups() -> None:
    with pytest.raises(ValueError, match="n_pairs"):
        ABConfig(n_pairs=3, n_controls=2, n_attention=2)
    with pytest.raises(ValueError, match="items"):
        build_session("r", _items(5), ABConfig())


# --- stats (review L6) ----------------------------------------------------------------------------
def test_stats_reject_degenerate_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        cluster_bootstrap_ci({})
    with pytest.raises(ValueError, match="empty"):
        cluster_bootstrap_ci({"a": []})
    with pytest.raises(ValueError, match="k"):
        wilson(11, 10)


# --- split (review M1) ----------------------------------------------------------------------------
def _ex(i: int, conv: str) -> Example:
    return Example("style", "ru", (Msg("user", f"q{i}", False), Msg("assistant", f"a{i}", True)), (f"r{i}",), conversation=conv)


@pytest.mark.parametrize("seed", range(12))
def test_one_huge_session_cannot_swallow_the_holdout(seed: int) -> None:
    ex = [_ex(i, "big") for i in range(80)] + [_ex(100 + i, f"small{i}") for i in range(20)]
    train, hold = split_by_conversation(ex, seed=seed, holdout_frac=0.1, min_holdout=5)
    assert train and hold
    assert len(hold) <= 2 * 10


# --- masking (review L2) --------------------------------------------------------------------------
def test_target_longer_than_max_len_is_dropped_not_truncated_into_a_headless_fragment() -> None:
    enc = lambda s: [ord(c) % 200 + 3 for c in s]  # noqa: E731
    ex = Example("style", "ru", (Msg("user", "привет", False), Msg("assistant", "я" * 300, True)), ("r",))
    assert encode_example(ex, enc, ChatTemplate(), max_len=64) is None


# --- timestamps (review L3) ---------------------------------------------------------------------------
def test_naive_timestamps_are_read_as_utc_regardless_of_local_timezone(monkeypatch) -> None:
    import datetime as dt

    from uki.dataset.style import _t

    monkeypatch.setenv("TZ", "Asia/Almaty")
    time.tzset()
    try:
        got = _t(SimpleNamespace(ts="2026-01-05T10:00:00"))
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()
    assert got == dt.datetime(2026, 1, 5, 10, tzinfo=dt.UTC).timestamp()


# --- cli (review L5) -------------------------------------------------------------------------------
def test_cli_does_not_leak_argv_changes(tmp_path, monkeypatch) -> None:
    import uki.cli as cli

    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "dummy.py").write_text("x = 1\n")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setitem(cli.SUITES, "dummy", "dummy.py")
    before = list(sys.argv)
    assert cli.main(["bench", "--suite", "dummy"]) == 0
    assert sys.argv == before


# --- cli: Stage 2 suites are reachable through `make bench` (I-5) -----------------------------------
def test_cli_lists_stage2_suites_and_files_exist() -> None:
    import uki.cli as cli

    for name in ("s2-night-sim", "gate2-analyze", "s2-parity", "s2-chaos", "s2-soak-dryrun", "s2-hot-room"):
        assert name in cli.SUITES
        assert (cli.ROOT / "benchmarks" / cli.SUITES[name]).is_file()
    assert {"s2-night-sim", "gate2-analyze", "s2-soak-dryrun", "s2-hot-room"} <= set(cli.ALL)  # cheap, network-free
    assert "s2-chaos" not in cli.ALL and "s2-parity" not in cli.ALL  # heavy: explicit only


def test_cli_seedless_suites_get_no_seed_flag(tmp_path, monkeypatch) -> None:
    import uki.cli as cli

    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "argv.py").write_text("import sys\nassert '--seed' not in sys.argv, sys.argv\n")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setitem(cli.SUITES, "gate2-analyze", "argv.py")
    assert cli.main(["bench", "--suite", "gate2-analyze"]) == 0


def test_cli_forwards_extra_args_without_the_separator(tmp_path, monkeypatch) -> None:
    import uki.cli as cli

    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "argv.py").write_text("import sys\nassert sys.argv[1:] == ['--seed', '42', '--steps', '3'], sys.argv\n")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setitem(cli.SUITES, "s2-chaos", "argv.py")
    assert cli.main(["bench", "--suite", "s2-chaos", "--", "--steps", "3"]) == 0
