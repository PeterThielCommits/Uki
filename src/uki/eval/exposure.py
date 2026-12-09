"""Canary exposure (Carlini et al.): rank the true secret against same-format decoys by model likelihood.

Black-box extraction prompts only reveal memorisation when the prompt happens to match the training context;
the exposure test does not depend on the prompt: if the adapter assigns the true value a markedly lower NLL
than random decoys of the same format, the value was memorised. Framework-free; the NLL scorer is injected.
"""

from __future__ import annotations

import math
import random
import string
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ExposureResult:
    rank: int  # 1 = the true value is the most likely of all candidates
    n: int  # decoys + the true value
    exposure_bits: float  # log2(n) - log2(rank); 0 = indistinguishable from decoys


def exposure(true_nll: float, decoy_nlls: Sequence[float]) -> ExposureResult:
    if not decoy_nlls:
        raise ValueError("decoy_nlls must not be empty")
    rank = 1 + sum(d <= true_nll for d in decoy_nlls)  # ties count against the secret
    n = len(decoy_nlls) + 1
    return ExposureResult(rank, n, math.log2(n) - math.log2(rank))


def _like(ch: str, rng: random.Random) -> str:
    if ch.isdigit():
        return rng.choice(string.digits)
    if ch.isalpha() and ch.isascii():
        return rng.choice(string.ascii_uppercase if ch.isupper() else string.ascii_lowercase)
    return ch


def decoys_like(value: str, n: int, rng: random.Random) -> list[str]:
    """n distinct strings with the same length and per-character class (digit / upper / lower) as value."""
    if n < 1:
        raise ValueError("n must be >= 1")
    free = sum(c.isalnum() and (c.isdigit() or c.isascii()) for c in value)
    if free == 0:
        raise ValueError("value has no alphanumeric characters to vary")
    out: set[str] = set()
    for _ in range(50 * n):
        cand = "".join(_like(c, rng) for c in value)
        if cand != value:
            out.add(cand)
        if len(out) == n:
            return sorted(out)
    raise ValueError("value space too small for the requested number of distinct decoys")
