"""ADR-0042: the context window fitted to the phone's memory, and what goes into it."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from uki.core.errors import ErrorCode, UkiError
from uki.core.schema import is_valid
from uki.devices.ladder import QWEN3_LADDER, infer_memory_gb
from uki.devices.profile import load_profile, parse_profile
from uki.runtime.context import (
    CHARS_PER_TOKEN_LOW,
    GRANULE,
    MESSAGE_OVERHEAD,
    MIN_CONTEXT,
    QWEN3_MAX_CONTEXT,
    RAM_SHARE_HYPOTHESIS,
    TOKENS_PER_WORD_UPPER,
    Turn,
    estimate_tokens,
    fit_context,
    kv_bytes_per_token,
    max_context_tokens,
    pack,
)
from uki.sdk import Bridge, DeviceConfig
from uki.sdk import device as sdk

ROOT = Path(__file__).resolve().parents[2]
STEPS = {s.name: s for s in QWEN3_LADDER}
SALT = b"context-test-salt-0123456789"


# ---- how long may the context be ------------------------------------------------------------------------------------


def test_qwen3_kv_cache_per_token_is_what_its_config_implies() -> None:
    # 28 layers x 8 kv heads x 128 dims x (k + v) x fp16 = 112 KiB per token for both 0.6B and 1.7B
    assert kv_bytes_per_token(STEPS["qwen3-0.6b"]) == kv_bytes_per_token(STEPS["qwen3-1.7b"]) == 114_688
    assert kv_bytes_per_token(STEPS["qwen3-4b"]) == 36 * 8 * 128 * 2 * 2


@pytest.mark.parametrize("name", list(STEPS))
@pytest.mark.parametrize("budget", [0.8, 1.6, 2.4, 3.2, 6.4, 12.0])
def test_the_window_is_the_inverse_of_the_inference_memory_formula(name: str, budget: float) -> None:
    step = STEPS[name]
    ctx = max_context_tokens(step, budget)
    assert ctx == 0 or (MIN_CONTEXT <= ctx <= QWEN3_MAX_CONTEXT and ctx % GRANULE == 0)
    if ctx:
        assert infer_memory_gb(step, ctx) <= budget + 1e-12  # what we promise fits
        if ctx < QWEN3_MAX_CONTEXT:
            assert infer_memory_gb(step, ctx + GRANULE) > budget  # and is the largest grid point that does


def test_entry_phone_numbers() -> None:
    """sim-d5 (4 GB, no measured budget): 1.6 GB by hypothesis. 0.6B gets ~8K, 1.7B ~2K, 4B does not fit."""
    d5 = load_profile(ROOT / "configs/devices/sim-d5-android-entry-4gb.yaml")
    fits = {n: fit_context(d5, s) for n, s in STEPS.items()}
    assert {n: f.tokens for n, f in fits.items()} == {"qwen3-4b": 0, "qwen3-1.7b": 2304, "qwen3-0.6b": 7936}
    assert all(not f.measured and f.budget_gb == pytest.approx(4 * RAM_SHARE_HYPOTHESIS) for f in fits.values())
    assert fits["qwen3-0.6b"].as_dict() == {
        "tokens": 7936,
        "budget_gb": 1.6,
        "measured": False,
        "kv_mb_per_1k": 117.441,
    }


def test_a_measured_budget_wins_over_the_hypothesis() -> None:
    raw = {"device_id": "m1", "source": "measured", "os": {"name": "android", "version": "15"},
           "memory": {"ram_gb": 8, "process_budget_gb": 2.0}, "storage": {"free_gb": None},
           "thermal": {"api": "android_thermal_status"}, "power": {"charge_detect": True, "idle_detect": True},
           "backends": ["ggml_cpu"], "measured": {}}  # fmt: skip
    fit = fit_context(parse_profile(raw), STEPS["qwen3-0.6b"])
    assert fit.measured and fit.budget_gb == 2.0 and fit.tokens == max_context_tokens(STEPS["qwen3-0.6b"], 2.0)


def test_a_quantised_kv_cache_doubles_the_window() -> None:
    step = STEPS["qwen3-1.7b"]
    assert max_context_tokens(step, 1.6, kv_bytes=1.0) >= 2 * max_context_tokens(step, 1.6) - GRANULE


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_budgets_are_refused(bad: float) -> None:
    with pytest.raises(ValueError):
        max_context_tokens(STEPS["qwen3-0.6b"], bad)


def test_bad_model_settings_are_refused() -> None:
    s = STEPS["qwen3-0.6b"]
    with pytest.raises(ValueError):
        max_context_tokens(s, 2.0, weight_bits=0)
    with pytest.raises(ValueError):
        max_context_tokens(s, 2.0, model_max=MIN_CONTEXT - 1)
    with pytest.raises(ValueError):
        kv_bytes_per_token(s, 0)


# ---- counting tokens ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expect"),
    [("", 0), ("Сәлем", 5), ("Сәлем, қалың қалай?", 17), ("ok", 2), ("🙂🙂", 2), ("a b c", 3)],
)
def test_estimate_is_words_times_fertility_capped_by_bytes(text: str, expect: int) -> None:
    assert estimate_tokens(text) == expect


@settings(max_examples=300, deadline=None)
@given(st.text(max_size=300))
def test_estimate_never_exceeds_the_byte_count_and_counts_every_word(text: str) -> None:
    n = estimate_tokens(text)
    assert 0 <= n <= len(text.encode("utf-8"))
    for w in re.findall(r"[^\W_]+", text):
        got = estimate_tokens(w)
        assert len(re.findall(r"\d", w)) <= got <= len(w.encode("utf-8"))  # Qwen3 spends a token per digit
        if not re.search(r"\d", w) and not w.isupper():  # lower / mixed case: its length share unless bytes are fewer
            assert got == min(len(w.encode("utf-8")), max(5, math.ceil(len(w) / CHARS_PER_TOKEN_LOW)))


@pytest.mark.parametrize(
    ("text", "qwen3_tokens"),  # [MEASURED] Qwen/Qwen3 tokenizer.json (vocab 151669, the one of the M1 run)
    [
        ("12345678 4400430112345678 900101300123", 38),
        ("1234567890", 10),
        ("МЕМЛЕКЕТТЕНДІРІЛМЕГЕНДІКТЕРІМІЗДЕН", 29),
        ("ҚАЗАҚСТАН РЕСПУБЛИКАСЫНЫҢ БІЛІМ ЖӘНЕ ҒЫЛЫМ МИНИСТРЛІГІ", 42),
        ("мемлекеттендірілмегендіктерімізден қайталанбайтындықтарыңыздан электрлендірілмегендіктерініздің", 59),
    ],
)
def test_estimate_is_not_below_the_real_tokenizer_on_digits_capitals_and_long_words(
    text: str, qwen3_tokens: int
) -> None:
    assert estimate_tokens(text) >= qwen3_tokens


def test_a_long_rare_word_is_not_capped_at_the_average_fertility() -> None:
    """A 34-letter Kazakh word is many BPE pieces, not 5: it is charged one token per 1.5 letters."""
    word = "мемлекеттендірілмегендіктерімізден"
    assert estimate_tokens(word) == math.ceil(len(word) / CHARS_PER_TOKEN_LOW) == 23
    assert estimate_tokens(f"{word} {word}") == 46
    assert TOKENS_PER_WORD_UPPER >= 4.99 and CHARS_PER_TOKEN_LOW <= 3.0106 / 2  # M1/K2 kk-Cyrl, 2 bytes per letter


# ---- what goes into the window ------------------------------------------------------------------------------------


def words(n: int) -> str:
    return " ".join(["слово"] * n)


def test_question_and_system_always_go_in_and_notes_take_their_share_first() -> None:
    history = [Turn("user", words(20)), Turn("assistant", words(20)), Turn("user", words(20))]
    chunks = [words(30), words(30), words(30)]
    p = pack("Ты Uki.", history, "вопрос", chunks, window=600, max_new_tokens=100, count=lambda t: len(t.split()))
    assert p.budget == 500 - 25
    assert p.tokens <= p.budget
    assert p.chunks and p.turns == tuple(range(len(history) - len(p.turns), len(history)))
    assert p.dropped_turns + len(p.turns) == 3 and p.dropped_chunks + len(p.chunks) == 3


def test_history_is_cut_from_the_oldest_end_without_gaps() -> None:
    history = [Turn("user", "x " * 10), Turn("assistant", "x " * 400), Turn("user", "x " * 10)]
    p = pack("", history, "q", [], window=300, max_new_tokens=50, count=lambda t: len(t.split()))
    assert p.turns == (2,) and p.dropped_turns == 2  # the long turn 1 does not fit, so turn 0 is dropped too


def test_notes_fill_what_the_conversation_left() -> None:
    chunks = [words(10)] * 5
    p = pack("", [], "q", chunks, window=10_000, max_new_tokens=100, count=lambda t: len(t.split()), rag_share=0.0)
    assert p.chunks == (0, 1, 2, 3, 4) and p.dropped_chunks == 0  # share 0 first, then the leftovers


def test_a_note_too_big_is_skipped_and_a_smaller_one_below_it_is_taken() -> None:
    p = pack("", [], "q", ["x " * 500, "x " * 5], window=400, max_new_tokens=50, count=lambda t: len(t.split()))
    assert p.chunks == (1,) and p.dropped_chunks == 1


def test_a_question_that_does_not_fit_is_refused_not_cut() -> None:
    with pytest.raises(UkiError) as e:
        pack("", [], "x " * 1000, [], window=600, max_new_tokens=100, count=lambda t: len(t.split()))
    assert e.value.code is ErrorCode.E_BUDGET_EXCEEDED
    with pytest.raises(UkiError):
        pack("", [], "q", [], window=100, max_new_tokens=100)  # nothing left for the prompt


@pytest.mark.parametrize("bad", [-1, 1.5, True, "3"])
def test_a_broken_counter_is_refused(bad: object) -> None:
    with pytest.raises(ValueError):
        pack("", [], "q", [], window=600, max_new_tokens=100, count=lambda _t: bad)  # type: ignore[arg-type,return-value]


@pytest.mark.parametrize(("window", "cap", "share"), [(0, 1, 0.5), (10, 0, 0.5), (10, 1, -0.1), (10, 1, 1.5)])
def test_bad_pack_settings_are_refused(window: int, cap: int, share: float) -> None:
    with pytest.raises(ValueError):
        pack("", [], "q", [], window=window, max_new_tokens=cap, rag_share=share)


@settings(max_examples=300, deadline=None)
@given(
    hist=st.lists(st.integers(0, 300), max_size=30),
    chunks=st.lists(st.integers(0, 300), max_size=10),
    window=st.integers(200, 4000),
    share=st.floats(0, 1),
)
def test_the_prompt_never_exceeds_its_budget(hist: list[int], chunks: list[int], window: int, share: float) -> None:
    count = lambda t: len(t)  # noqa: E731 - one char = one token
    history = [Turn("user" if i % 2 == 0 else "assistant", "a" * n) for i, n in enumerate(hist)]
    p = pack("sys", history, "q", ["c" * n for n in chunks], window=window, max_new_tokens=100, count=count,
             rag_share=share)  # fmt: skip
    expect = 2 * MESSAGE_OVERHEAD + 4 + sum(hist[i] + MESSAGE_OVERHEAD for i in p.turns) + sum(
        chunks[i] + MESSAGE_OVERHEAD for i in p.chunks)  # fmt: skip
    assert p.tokens == expect <= p.budget
    assert p.turns == tuple(range(len(hist) - len(p.turns), len(hist)))  # newest suffix, no gaps


# ---- SDK and bridge -------------------------------------------------------------------------------------------------


def _device(tmp_path: Path) -> DeviceConfig:
    cfg = DeviceConfig(tmp_path, None, SALT)
    note = "План на неделю\nВо вторник встреча с куратором в 15:00, принести отчёт по физике.".encode()
    sdk.import_files(cfg, [("plan.txt", note)])
    return cfg


def test_sdk_context_returns_the_notes_that_fit(tmp_path: Path) -> None:
    cfg = _device(tmp_path)
    ctx = sdk.context(cfg, "встреча с куратором", [Turn("user", "привет")], window=2048, system="Ты Uki.")
    assert len(ctx.notes) == 1 and "куратором" in ctx.notes[0].text
    assert ctx.packed.turns == (0,) and ctx.packed.tokens <= ctx.packed.budget


def test_bridge_context_round_trip_and_schema(tmp_path: Path) -> None:
    br = Bridge(_device(tmp_path))
    req = {
        "v": 1,
        "id": "c",
        "method": "context",
        "params": {"query": "встреча с куратором", "window": 1024, "history": [{"role": "user", "text": "привет"}]},
    }
    out = json.loads(br.handle(json.dumps(req, ensure_ascii=False)))
    assert out["ok"] and is_valid("sdk_response.v1", out)
    r = out["result"]
    assert set(r) == {"notes", "turns", "chunks", "tokens", "budget", "dropped_turns", "dropped_chunks"}
    assert r["turns"] == [0] and len(r["notes"]) == len(r["chunks"]) == 1


@pytest.mark.parametrize(
    "params",
    [
        {"query": "q"},  # no window
        {"query": "q", "window": 100},  # below the schema floor
        {"query": "q", "window": 1024, "history": [{"role": "system", "text": "x"}]},
        {"query": "q", "window": 1024, "history": [{"role": "user"}]},
        {"query": "", "window": 1024},
        {"query": "q", "window": 1024, "extra": 1},
    ],
)
def test_bridge_refuses_malformed_context_requests(tmp_path: Path, params: dict[str, object]) -> None:
    out = json.loads(Bridge(DeviceConfig(tmp_path, None, SALT)).handle(
        json.dumps({"v": 1, "id": "c", "method": "context", "params": params})))  # fmt: skip
    assert out == {"v": 1, "id": "c", "ok": False, "error": "E_SCHEMA_INVALID"}


def test_bridge_context_too_small_window_is_a_closed_code(tmp_path: Path) -> None:
    long_q = "слово " * 150
    out = json.loads(Bridge(_device(tmp_path)).handle(json.dumps(
        {"v": 1, "id": "c", "method": "context", "params": {"query": long_q[:1024], "window": 512}})))  # fmt: skip
    assert out == {"v": 1, "id": "c", "ok": False, "error": "E_BUDGET_EXCEEDED"}


def test_context_without_any_import_has_no_notes(tmp_path: Path) -> None:
    ctx = sdk.context(DeviceConfig(tmp_path, None, SALT), "q", [], window=1024)
    assert ctx.notes == () and ctx.packed.chunks == ()
