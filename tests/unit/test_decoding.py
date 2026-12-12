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
    MAX_PENALTY,
    DecodingConfig,
    decode,
    next_token,
    penalize,
)
from uki.sdk import Bridge, DeviceConfig

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "decoding.json"


def test_default_is_what_the_real_export_night_measured() -> None:
    cfg = DecodingConfig()
    assert cfg.repetition_penalty == DEFAULT_REPETITION_PENALTY == 1.15  # ADR-0028, night 6034dc1
    assert cfg.as_dict() == {"strategy": "greedy", "max_new_tokens": 256, "repetition_penalty": 1.15}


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
    for run in g["decode"]:
        ids, out = list(run["prompt"]), []
        for _ in range(run["max_new_tokens"]):
            tok = choose32(g["bigram"][ids[-1]], ids, run["repetition_penalty"])
            if tok == g["end_id"]:
                break
            ids.append(tok)
            out.append(tok)
        assert out == run["expect"]["tokens"], run["name"]
    assert {r["name"]: r["expect"]["stopped"] for r in g["decode"]} == {
        "plain_greedy_loops_to_the_cap": False, "penalty_ends_the_turn": True,
        "penalty_from_another_prompt": True, "too_mild_penalty_still_loops": False}  # fmt: skip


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
    assert default["result"]["decoding"] == {"strategy": "greedy", "max_new_tokens": 256, "repetition_penalty": 1.15}
    custom = DeviceConfig(tmp_path, None, salt, decoding=DecodingConfig(max_new_tokens=128, repetition_penalty=1.2))
    out = json.loads(Bridge(custom).handle('{"v":1,"id":"s","method":"status","params":{}}'))
    assert out["result"]["decoding"] == {"strategy": "greedy", "max_new_tokens": 128, "repetition_penalty": 1.2}
