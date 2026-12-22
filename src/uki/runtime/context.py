"""The answer's context, fitted to the phone (ADR-0042): how many tokens fit, and what goes into them.

Two questions every on-device chat app answers, and the core answered nowhere:

1. **How long may the context be on this phone?** `fit_context` inverts the inference memory formula of
   `uki.devices.ladder.infer_memory_gb`: the budget left after the quantised weights and the runtime overhead,
   divided by the KV cache one token costs (`2 x layers x kv_heads x head_dim x kv_bytes`), rounded down to a
   multiple of `GRANULE` and capped at the model's trained window. The budget is the profile's measured process
   budget; a simulated profile has none, so the fit uses `RAM_SHARE_HYPOTHESIS` of its RAM and says so (I-7).
2. **What goes into the window?** `pack` builds the prompt the runtime will see under that window minus the answer's
   `max_new_tokens`: the system prompt and the new question always, then the user's own retrieved notes (best rank
   first, at most `rag_share` of what is left), then the conversation newest turn first and without gaps, then more
   notes if room remains. What was dropped is reported as counts only (I-2): the app can say "older messages were left
   out", never which ones.

Tokens are counted by the runtime's tokenizer when the app has one (`count`); otherwise `estimate_tokens` gives a
conservative estimate from the measured Qwen3 fertility on Kazakh Cyrillic, the worst of our languages: 4.735 tokens per
word on Belebele (M1, run 20261212-b985a1a-5e2a9f), 4.99 on the K2 corpus (`docs/ml/REPORTS/K2.md`).
Nothing here runs a model or opens a socket.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from uki.core.errors import ErrorCode, UkiError
from uki.devices.ladder import GB, OVERHEAD_GB, Q4_BITS, ModelStep
from uki.devices.profile import DeviceProfile

GRANULE = 256  # runtimes allocate the KV cache in blocks; a window off the grid wastes the tail
MIN_CONTEXT = 1024  # below this a chat turn plus one note does not fit: the model does not fit the phone
QWEN3_MAX_CONTEXT = 32_768  # native window of the Qwen3 ladder (config.json, SOURCES S-01), YaRN not assumed
KV_BYTES_FP16 = 2.0
RAM_SHARE_HYPOTHESIS = 0.4  # [HYPOTHESIS] share of RAM an app may hold in the foreground until S-0 measures it
TOKENS_PER_WORD_UPPER = 5.0  # [MEASURED] Qwen3 kk-Cyrl: 4.735 tok/word (M1), 4.99 (K2); the larger, rounded up
# [MEASURED] Qwen3 kk-Cyrl 3.0106 bytes/token (M1) = 1.505 Cyrillic letters per token, the fewest of our languages
CHARS_PER_TOKEN_LOW = 1.5
MESSAGE_OVERHEAD = 8  # chat-template ids around one message (<|im_start|>role\n ... <|im_end|>\n is 5 in Qwen3)
DEFAULT_RAG_SHARE = 0.5
SAFETY_MARGIN = 0.05  # of the prompt budget, against an estimate that undercounts one unusual text

_WORD = re.compile(r"[^\W_]+")
_DIGIT = re.compile(r"\d")
_SPACE_BEFORE_DIGIT = re.compile(r"\s(?=\d)")  # [MEASURED] Qwen3 keeps this space as its own token
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class ContextFit:
    tokens: int  # 0 = the model does not fit the phone with a usable window
    budget_gb: float
    measured: bool  # False: the budget is RAM_SHARE_HYPOTHESIS of RAM, not a measured process budget
    kv_mb_per_1k: float  # KV cache per 1024 tokens, MB: what each extra page of context costs

    def as_dict(self) -> dict[str, object]:
        return {"tokens": self.tokens, "budget_gb": round(self.budget_gb, 3), "measured": self.measured,
                "kv_mb_per_1k": round(self.kv_mb_per_1k, 3)}  # fmt: skip


def kv_bytes_per_token(step: ModelStep, kv_bytes: float = KV_BYTES_FP16) -> float:
    """Keys and values of every layer for one token (grouped-query attention: kv_heads, not heads)."""
    if not (math.isfinite(kv_bytes) and kv_bytes > 0):
        raise ValueError("kv_bytes must be positive")
    return 2 * step.layers * step.kv_heads * step.head_dim * kv_bytes


def max_context_tokens(
    step: ModelStep,
    budget_gb: float,
    *,
    weight_bits: float = Q4_BITS,
    kv_bytes: float = KV_BYTES_FP16,
    model_max: int = QWEN3_MAX_CONTEXT,
) -> int:
    """Largest window (multiple of GRANULE, at most `model_max`) whose KV cache fits next to the weights; 0 if the
    largest such window is below MIN_CONTEXT. The inverse of `infer_memory_gb` at the same weight bits."""
    if not (math.isfinite(budget_gb) and budget_gb > 0):
        raise ValueError("budget_gb must be positive")
    if not (math.isfinite(weight_bits) and weight_bits > 0):
        raise ValueError("weight_bits must be positive")
    if model_max < MIN_CONTEXT:
        raise ValueError(f"model_max must be >= {MIN_CONTEXT}")
    free = (budget_gb - step.params * weight_bits / 8 / GB - OVERHEAD_GB) * GB
    if free <= 0:
        return 0
    tokens = min(model_max, int(free // kv_bytes_per_token(step, kv_bytes)))
    tokens -= tokens % GRANULE
    return tokens if tokens >= MIN_CONTEXT else 0


def fit_context(profile: DeviceProfile, step: ModelStep, *, kv_bytes: float = KV_BYTES_FP16) -> ContextFit:
    """The window for `step` on `profile`: measured process budget if there is one, else the RAM-share hypothesis."""
    measured = profile.memory.process_budget_gb
    budget = measured if measured is not None else profile.memory.ram_gb * RAM_SHARE_HYPOTHESIS
    return ContextFit(
        tokens=max_context_tokens(step, budget, kv_bytes=kv_bytes),
        budget_gb=budget,
        measured=measured is not None,
        kv_mb_per_1k=kv_bytes_per_token(step, kv_bytes) * 1024 / 1e6,
    )


def _word_tokens(word: str) -> int:
    digits = len(_DIGIT.findall(word))  # [MEASURED] Qwen3 splits numbers into single digits: one token each
    letters = _DIGIT.sub("", word)
    if not letters:
        return digits
    # capitals are rarer in the BPE vocabulary (34-letter Kazakh word: 29 tokens in capitals, 22 in lower case)
    per_token = 1.0 if letters.isupper() else CHARS_PER_TOKEN_LOW
    cost = max(math.ceil(TOKENS_PER_WORD_UPPER), math.ceil(len(letters) / per_token))
    return digits + min(len(letters.encode("utf-8")), cost)


def estimate_tokens(text: str) -> int:
    """Conservative estimate of Qwen3 tokens, not a bound. Each digit, and a space before a number, costs one token. The letters of a word cost the
    worst measured fertility (5 tokens) or, if there are more of them, one token per CHARS_PER_TOKEN_LOW letters (per
    letter in all capitals): a long rare word is many pieces, not the average 5. Every other symbol costs one token.
    Never above the UTF-8 byte count (a byte-level BPE never needs more than one token per byte). The app's own
    tokenizer, passed to `pack` as `count`, is exact."""
    words = sum(_word_tokens(w) for w in _WORD.findall(text))
    symbols = len(_SPACE.sub("", _WORD.sub("", text)))
    spaces = len(_SPACE_BEFORE_DIGIT.findall(text))
    return min(len(text.encode("utf-8")), words + symbols + spaces)


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True)
class Packed:
    """What the runtime's prompt holds: indices into the caller's lists, so no user text is copied or logged."""

    turns: tuple[int, ...]  # kept history turns, oldest first (a contiguous newest suffix of the history)
    chunks: tuple[int, ...]  # kept retrieved notes, best rank first
    tokens: int  # prompt tokens by the counter, template overhead included
    budget: int  # tokens available to the prompt: window - max_new_tokens - safety margin
    dropped_turns: int
    dropped_chunks: int

    def as_dict(self) -> dict[str, object]:
        return {"turns": list(self.turns), "chunks": list(self.chunks), "tokens": self.tokens, "budget": self.budget,
                "dropped_turns": self.dropped_turns, "dropped_chunks": self.dropped_chunks}  # fmt: skip


def pack(
    system: str,
    history: Sequence[Turn],
    query: str,
    chunks: Sequence[str],
    *,
    window: int,
    max_new_tokens: int,
    count: Callable[[str], int] = estimate_tokens,
    rag_share: float = DEFAULT_RAG_SHARE,
) -> Packed:
    """Fit system prompt, notes and conversation into `window` with room for the answer.

    Raises E_BUDGET_EXCEEDED when the system prompt and the question alone do not fit: the app must shorten the
    question or pick a smaller answer cap, the core never cuts the user's own question.
    """
    if window < 1 or max_new_tokens < 1:
        raise ValueError("window and max_new_tokens must be positive")
    if not (math.isfinite(rag_share) and 0 <= rag_share <= 1):
        raise ValueError("rag_share must be in [0, 1]")
    raw = window - max_new_tokens
    budget = raw - math.ceil(raw * SAFETY_MARGIN) if raw > 0 else raw

    def cost(text: str) -> int:
        n = count(text)
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("count must return a non-negative int")
        return n + MESSAGE_OVERHEAD

    used = (cost(system) if system else 0) + cost(query)
    if used > budget:
        raise UkiError(ErrorCode.E_BUDGET_EXCEEDED)

    chunk_cost = [cost(c) for c in chunks]
    kept_chunks: set[int] = set()

    def add_chunks(limit: int) -> None:
        nonlocal used
        spent = sum(chunk_cost[i] for i in kept_chunks)
        for i, c in enumerate(chunk_cost):
            if i not in kept_chunks and spent + c <= limit and used + c <= budget:
                kept_chunks.add(i)
                spent += c
                used += c

    add_chunks(math.floor((budget - used) * rag_share))
    kept_turns = 0
    for turn in reversed(history):  # newest first; the first turn that does not fit ends the history (no gaps)
        c = cost(turn.text)
        if used + c > budget:
            break
        used += c
        kept_turns += 1
    add_chunks(budget)  # notes may take what the conversation left
    first = len(history) - kept_turns
    return Packed(
        turns=tuple(range(first, len(history))),
        chunks=tuple(sorted(kept_chunks)),
        tokens=used,
        budget=budget,
        dropped_turns=first,
        dropped_chunks=len(chunks) - len(kept_chunks),
    )
