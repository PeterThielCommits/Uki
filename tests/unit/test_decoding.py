"""ADR-0029: the device's answer decoding (greedy + repetition penalty) as the reference every port reproduces."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.runtime.decoding import (
    DEFAULT_REPETITION_PENALTY,
    LOOP_MAX_PERIOD,
    MAX_PENALTY,
    DecodingConfig,
    decode,
    loop_span,
    next_token,
    penalize,
)
from uki.sdk import Bridge, DeviceConfig

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "decoding.json"


def test_default_is_what_the_real_export_night_measured() -> None:
    cfg = DecodingConfig()
    assert cfg.repetition_penalty == DEFAULT_REPETITION_PENALTY == 1.15  # ADR-0028, night 6034dc1
    assert cfg.as_dict() == {"strategy": "greedy", "max_new_tokens": 256, "repetition_penalty": 1.15,
                             "loop_repeats": 4, "loop_min_span": 32}  # fmt: skip


@pytest.mark.parametrize("bad", [0.99, 0.0, -1.0, MAX_PENALTY + 0.01, math.inf, math.nan, True, "1.1"])
def test_penalty_outside_its_range_is_refused(bad: object) -> None:
    with pytest.raises(ValueError):
        DecodingConfig(repetition_penalty=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -1, 4097, 1.5, True])
def test_max_new_tokens_outside_its_range_is_refused(bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        DecodingConfig(max_new_tokens=bad)  # type: ignore[arg-type]


def test_bad_scores_and_ids_are_refused() -> None:
    with pytest.raises(ValueError):
        penalize([1.0, math.nan], [0], 1.15)
    with pytest.raises(ValueError):
        penalize([1.0, 2.0], [2], 1.15)
    with pytest.raises(ValueError):
        penalize([1.0, 2.0], [-1], 1.15)
    with pytest.raises(ValueError):
        next_token([], [], 1.15)


@settings(max_examples=200, deadline=None)
@given(
    scores=st.lists(st.floats(-50, 50, allow_nan=False), min_size=1, max_size=30),
    data=st.data(),
    penalty=st.floats(1.0, MAX_PENALTY),
)
def test_penalty_only_ever_lowers_a_seen_score_and_never_touches_others(
    scores: list[float], data: st.DataObject, penalty: float
) -> None:
    ctx = data.draw(st.lists(st.integers(0, len(scores) - 1), max_size=40))
    out = penalize(scores, ctx, penalty)
    for i, (before, after) in enumerate(zip(scores, out, strict=True)):
        if i in ctx:
            assert after <= before and (after < 0) == (before < 0)
        else:
            assert after == before
    tok = next_token(scores, ctx, penalty)
    assert out[tok] == max(out) and tok == out.index(max(out))


def test_decode_stops_before_the_end_id_and_respects_the_cap() -> None:
    table = {0: [0.0, 1.0, 0.5], 1: [1.0, 0.0, 0.9]}  # 2 ends the turn
    looped = decode(lambda ids: table[ids[-1]], [0], [2], DecodingConfig(max_new_tokens=5, repetition_penalty=1.0))
    assert looped.tokens == (1, 0, 1, 0, 1) and not looped.stopped
    ended = decode(lambda ids: table[ids[-1]], [0], [2], DecodingConfig(max_new_tokens=5, repetition_penalty=1.15))
    assert ended.tokens == (1,) and ended.stopped


def test_golden_vectors_survive_float32_ports() -> None:
    """A port computes in float32: every golden choice must keep its winner with float32 arithmetic."""
    g = json.loads(GOLDEN.read_text(encoding="utf-8"))

    def choose32(scores: list[float], ctx: list[int], p: float) -> int:
        s = np.asarray(scores, dtype=np.float32)
        for t in set(ctx):
            s[t] = s[t] * np.float32(p) if s[t] < 0 else s[t] / np.float32(p)
        return int(np.argmax(s))

    for c in g["penalize"]:
        got = np.asarray(c["scores"], dtype=np.float32)
        for t in set(c["context"]):
            got[t] = got[t] * np.float32(c["penalty"]) if got[t] < 0 else got[t] / np.float32(c["penalty"])
        np.testing.assert_allclose(got, c["expect"], rtol=1e-6, err_msg=c["name"])
    for c in g["next_token"]:
        assert choose32(c["scores"], c["context"], c["penalty"]) == c["expect"], c["name"]
    def port_loop(out: list[int], reps: int, min_span: int) -> int | None:
        """The loop rule as written in the golden file, independent of `loop_span`: kept length or None."""
        n = len(out)
        for p in range(1, min(64, n // reps if reps else 0) + 1):
            span = max(reps * p, min_span)
            if span <= n and out[n - span + p :] == out[n - span : n - p]:
                return n - span + p
        return None

    for run in g["decode"]:
        ids, out, ended, looped = list(run["prompt"]), [], False, False
        for _ in range(run["max_new_tokens"]):
            tok = choose32(g["bigram"][ids[-1]], ids, run["repetition_penalty"])
            if tok == g["end_id"]:
                ended = True
                break
            ids.append(tok)
            out.append(tok)
            keep = port_loop(out, run["loop_repeats"], run["loop_min_span"])
            if keep is not None:
                out, looped = out[:keep], True
                break
        assert out == run["expect"]["tokens"], run["name"]
        assert (ended, looped) == (run["expect"]["stopped"], run["expect"]["looped"]), run["name"]
    assert {r["name"]: (r["expect"]["stopped"], r["expect"]["looped"]) for r in g["decode"]} == {
        "plain_greedy_loops_to_the_cap": (False, False), "penalty_ends_the_turn": (True, False),
        "penalty_from_another_prompt": (True, False), "too_mild_penalty_still_loops": (False, False),
        "loop_stop_keeps_one_cycle": (False, True), "loop_stop_off_runs_to_the_cap": (False, False),
        "default_loop_stop_cuts_mild_penalty": (False, True), "min_span_waits_for_more_copies": (False, True)}  # fmt: skip


def test_matches_the_hugging_face_processor_the_lab_measured_with() -> None:
    torch = pytest.importorskip("torch")
    proc_mod = pytest.importorskip("transformers.generation.logits_process")
    rng = random.Random(7)
    for _ in range(50):
        vocab = rng.randint(2, 40)
        scores = [rng.uniform(-8, 8) for _ in range(vocab)]
        ctx = [rng.randrange(vocab) for _ in range(rng.randint(1, 30))]
        p = rng.uniform(1.0, MAX_PENALTY)
        proc = proc_mod.RepetitionPenaltyLogitsProcessor(penalty=p)
        hf = proc(torch.tensor([ctx]), torch.tensor([scores], dtype=torch.float64))[0].tolist()
        assert penalize(scores, ctx, p) == pytest.approx(hf, rel=1e-12)
        assert next_token(scores, ctx, p) == int(torch.argmax(torch.tensor(hf)))


def test_status_hands_the_app_its_decoding(tmp_path: Path) -> None:
    salt = b"decoding-test-salt-0123"
    default = json.loads(Bridge(DeviceConfig(tmp_path, None, salt)).handle('{"v":1,"id":"s","method":"status","params":{}}'))
    assert default["result"]["decoding"] == {"strategy": "greedy", "max_new_tokens": 256, "repetition_penalty": 1.15,
                                             "loop_repeats": 4, "loop_min_span": 32}  # fmt: skip
    custom = DeviceConfig(tmp_path, None, salt,
                          decoding=DecodingConfig(max_new_tokens=128, repetition_penalty=1.2, loop_repeats=0))  # fmt: skip
    out = json.loads(Bridge(custom).handle('{"v":1,"id":"s","method":"status","params":{}}'))
    assert out["result"]["decoding"] == {"strategy": "greedy", "max_new_tokens": 128, "repetition_penalty": 1.2,
                                         "loop_repeats": 0, "loop_min_span": 32}  # fmt: skip


# ---- ADR-0041: loop stop ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("field", "bad"), [("loop_repeats", 1), ("loop_repeats", -1), ("loop_repeats", 65),
                                            ("loop_repeats", True), ("loop_repeats", 2.0), ("loop_min_span", 0),
                                            ("loop_min_span", 4097), ("loop_min_span", False)])  # fmt: skip
def test_loop_settings_outside_their_range_are_refused(field: str, bad: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        DecodingConfig(**{field: bad})  # type: ignore[arg-type]


def _script(tokens: list[int], prompt_len: int = 1, end: int = 99, vocab: int = 100):
    """A fake model that emits `tokens` in order, then the end id; the penalty cannot change a 100-point lead."""

    def step(ids: list[int] | tuple[int, ...]) -> list[float]:
        k = len(ids) - prompt_len
        scores = [0.0] * vocab
        scores[tokens[k] if k < len(tokens) else end] = 100.0
        return scores

    return step


def test_a_stuck_line_is_cut_to_one_copy_and_the_answer_before_it_is_kept() -> None:
    intro = [10, 11, 12, 13, 14]
    line = [20, 21, 22, 23, 24, 25, 26]  # a list line of 7 ids repeated until the cap
    r = decode(_script(intro + line * 30), [0], [99], DecodingConfig(max_new_tokens=200))
    assert r.looped and not r.stopped
    assert list(r.tokens) == intro + line  # one copy of the line, the intro intact


def test_short_legitimate_repeats_are_left_alone() -> None:
    laugh = [30, 31] * 6 + [40, 41, 42]  # "ха-ха" x6 = 12 ids < loop_min_span 32, then the answer ends
    r = decode(_script(laugh), [0], [99], DecodingConfig())
    assert r.stopped and not r.looped and list(r.tokens) == laugh


def test_loop_stop_off_is_the_adr_0029_behaviour() -> None:
    r = decode(_script([5, 6] * 100), [0], [99], DecodingConfig(max_new_tokens=50, loop_repeats=0))
    assert len(r.tokens) == 50 and not r.looped and not r.stopped


def test_a_cycle_longer_than_the_max_period_is_not_a_loop() -> None:
    para = list(range(1, LOOP_MAX_PERIOD + 2))  # 65 distinct ids
    assert loop_span(para * 4, 4, 32) is None
    assert loop_span(para[:LOOP_MAX_PERIOD] * 4, 4, 32) == (LOOP_MAX_PERIOD, 4 * LOOP_MAX_PERIOD)


def test_the_prompt_never_counts_towards_a_loop() -> None:
    r = decode(_script([7] * 3 + [8], prompt_len=40), [7] * 40, [99], DecodingConfig())  # the prompt is all 7s
    assert r.stopped and list(r.tokens) == [7, 7, 7, 8]


@settings(max_examples=200, deadline=None)
@given(
    toks=st.lists(st.integers(0, 4), min_size=0, max_size=120),
    reps=st.integers(2, 6),
    span=st.integers(1, 40),
)
def test_the_kept_answer_never_contains_the_loop_that_stopped_it(toks: list[int], reps: int, span: int) -> None:
    cfg = DecodingConfig(max_new_tokens=200, loop_repeats=reps, loop_min_span=span)
    r = decode(_script(toks), [0], [99], cfg)
    out = list(r.tokens)
    assert out == toks[: len(out)]  # the stop only ever cuts, never rewrites
    for i in range(1, len(out) + 1):  # no prefix of the kept answer already met the rule
        assert loop_span(out[:i], reps, span) is None
    first = next((m for m in range(1, len(toks) + 1) if loop_span(toks[:m], reps, span) is not None), None)
    assert r.looped == (first is not None)
    if first is not None:
        period, cut = loop_span(toks[:first], reps, span)  # type: ignore[misc]
        assert len(out) == first - cut + period  # stopped at the first step the rule held, one copy kept
