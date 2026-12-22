"""How the device turns the model's scores into an answer: the one rule every port implements (ADR-0029).

Greedy decoding with a repetition penalty. Plain greedy decoding makes a 0.6B model go round in circles, with or
without an adapter: on the real export of ADR-0028 the base model hit the token cap on 3 of 8 prompts and the tuned
one repeated the same list line until the cap. The penalty is applied to every token id already in the context
(prompt and generated so far), each id once:

    score < 0  ->  score * penalty
    score >= 0 ->  score / penalty

then the next token is the highest score, the lowest id on a tie. This is the rule of the Hugging Face
`RepetitionPenaltyLogitsProcessor`, which the lab measured with; `tests/golden/decoding.json` pins it for ports.
The core runs no model itself (the native runtime does), so this module is the reference, not the hot path.

Loop stop (ADR-0041): the penalty makes loops rarer, not impossible (ADR-0028 saw a 1.05 penalty still loop, and the
penalty fades once every token of a cycle is already in the context). When the generated tail is one cycle of at most
`LOOP_MAX_PERIOD` ids repeated `loop_repeats` times and covering at least `loop_min_span` ids, the answer stops and
keeps one copy of the cycle: the user sees the sentence once instead of until the token cap. Only generated ids are
checked, never the prompt; `loop_repeats = 0` turns the stop off and gives the ADR-0029 behaviour exactly.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass

DEFAULT_REPETITION_PENALTY = 1.15  # ADR-0028 night 6034dc1: 7 of 8 answers end on their own, 0 loop
DEFAULT_MAX_NEW_TOKENS = 256
MAX_PENALTY = 2.0  # a guard rail against a misconfigured app, not a measured threshold
MAX_NEW_TOKENS_CAP = 4096
# [PROPOSAL] ADR-0041: a structural guard rail, not a tuned optimum. 4 copies covering >= 32 ids leaves short
# legitimate repeats alone ("ха-ха-ха", a three-item list with the same prefix) and catches a line repeated to the cap.
DEFAULT_LOOP_REPEATS = 4
DEFAULT_LOOP_MIN_SPAN = 32
LOOP_MAX_PERIOD = 64  # a longer cycle is a paragraph, not a stuck model; the cap still bounds it
MAX_LOOP_REPEATS = 64


@dataclass(frozen=True)
class DecodingConfig:
    """What the app's runtime decodes with; `sdk.status` hands it over so no port hard-codes a number."""

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    loop_repeats: int = DEFAULT_LOOP_REPEATS  # 0 = loop stop off (ADR-0029 behaviour)
    loop_min_span: int = DEFAULT_LOOP_MIN_SPAN

    def __post_init__(self) -> None:
        if isinstance(self.max_new_tokens, bool) or not isinstance(self.max_new_tokens, int):
            raise TypeError("max_new_tokens must be an int")
        if not 1 <= self.max_new_tokens <= MAX_NEW_TOKENS_CAP:
            raise ValueError(f"max_new_tokens must be in [1, {MAX_NEW_TOKENS_CAP}]")
        p = self.repetition_penalty
        if isinstance(p, bool) or not isinstance(p, int | float) or not math.isfinite(p) or not 1.0 <= p <= MAX_PENALTY:
            raise ValueError(f"repetition_penalty must be a finite number in [1.0, {MAX_PENALTY}]")
        for name in ("loop_repeats", "loop_min_span"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{name} must be an int")
        if self.loop_repeats != 0 and not 2 <= self.loop_repeats <= MAX_LOOP_REPEATS:
            raise ValueError(f"loop_repeats must be 0 (off) or in [2, {MAX_LOOP_REPEATS}]")
        if not 1 <= self.loop_min_span <= MAX_NEW_TOKENS_CAP:
            raise ValueError(f"loop_min_span must be in [1, {MAX_NEW_TOKENS_CAP}]")

    def as_dict(self) -> dict[str, object]:
        return {"strategy": "greedy", **asdict(self)}


@dataclass(frozen=True)
class Decoded:
    tokens: tuple[int, ...]  # generated ids, the end-of-turn id not included
    stopped: bool  # True: the model ended the turn; False: the answer hit max_new_tokens or was cut as a loop
    looped: bool = False  # True: cut by the loop stop, one copy of the cycle kept (ADR-0041)


def penalize(scores: Sequence[float], context: Iterable[int], penalty: float) -> list[float]:
    """Scores after the repetition penalty: every id present in `context` is penalized once, others untouched."""
    out = [float(s) for s in scores]
    if any(math.isnan(s) for s in out):
        raise ValueError("scores contain NaN")
    if penalty == 1.0:
        return out
    for t in set(context):
        if not 0 <= t < len(out):
            raise ValueError("context id outside the vocabulary")
        out[t] = out[t] * penalty if out[t] < 0 else out[t] / penalty
    return out


def next_token(scores: Sequence[float], context: Iterable[int], penalty: float) -> int:
    """The highest penalized score; the lowest id wins a tie (what `argmax` returns)."""
    pen = penalize(scores, context, penalty)
    if not pen:
        raise ValueError("empty scores")
    best = max(pen)
    return pen.index(best)


def loop_span(tokens: Sequence[int], repeats: int, min_span: int, max_period: int = LOOP_MAX_PERIOD) -> tuple[int, int] | None:
    """(period, span) of the shortest cycle the tail of `tokens` repeats, or None.

    The tail of `span = max(repeats * period, min_span)` ids must have period `period` (every id equals the id
    `period` places before it). `repeats = 0` never finds a loop.
    """
    if repeats == 0:
        return None
    n = len(tokens)
    for p in range(1, min(max_period, n // repeats) + 1):
        span = max(repeats * p, min_span)
        if span > n or tokens[n - 1] != tokens[n - 1 - p]:
            continue
        if all(tokens[i] == tokens[i - p] for i in range(n - span + p, n)):
            return p, span
    return None


def decode(
    step: Callable[[Sequence[int]], Sequence[float]], prompt: Sequence[int], end_ids: Iterable[int], cfg: DecodingConfig
) -> Decoded:
    """Reference loop: `step(ids)` gives the next-token scores for the ids so far (prompt + generated)."""
    ends = frozenset(end_ids)
    ids = list(prompt)
    out: list[int] = []
    for _ in range(cfg.max_new_tokens):
        tok = next_token(step(ids), ids, cfg.repetition_penalty)
        if tok in ends:
            return Decoded(tuple(out), True)
        ids.append(tok)
        out.append(tok)
        hit = loop_span(out, cfg.loop_repeats, cfg.loop_min_span)
        if hit is not None:
            period, span = hit
            return Decoded(tuple(out[: len(out) - span + period]), False, looped=True)
    return Decoded(tuple(out), False)
