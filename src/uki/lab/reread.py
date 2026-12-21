"""Paired prompt repetition experiment on the same adapter and hold-out."""

from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from uki.eval.before_after import build_cards, summarize


def compare_reread(
    prompts: Sequence[str],
    replies: Sequence[str],
    answer: Callable[[str], str],
    count_tokens: Callable[[str], int],
    *,
    budget: int,
    seed: int,
) -> dict[str, Any]:
    """Count rendered inputs, excluding the reserved completion. Never truncate either arm."""
    if budget <= 0:
        raise ValueError("no input budget left after reserving output tokens")

    def twice(prompt: str) -> str:
        return f"{prompt}\n\n{prompt}"

    eligible = []
    single = double = blank = skipped = 0
    for prompt in prompts:
        if not prompt.strip():
            blank += 1
            continue
        one, two = count_tokens(prompt), count_tokens(twice(prompt))
        if max(one, two) > budget:
            skipped += 1
            continue
        eligible.append(prompt)
        single += one
        double += two
    cards, dropped = build_cards(eligible, replies, answer, lambda p: answer(twice(p)))
    return {
        "summary": asdict(summarize(cards, dropped, seed=seed)),
        "single_tokens": single,
        "double_tokens": double,
        "skipped_blank": blank,
        "skipped_budget": skipped,
    }
