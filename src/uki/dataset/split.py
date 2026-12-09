"""Hold-out by conversation/document (never by row) so future-style leakage cannot inflate metrics."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from uki.dataset.types import Example


def _bucket(key: str, seed: int) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_by_conversation(
    examples: Sequence[Example], seed: int, holdout_frac: float = 0.1, min_holdout: int = 50
) -> tuple[list[Example], list[Example]]:
    """Whole refs go to hold-out together: any example sharing a source_ref with a hold-out example moves too."""
    groups: dict[str, list[int]] = {}
    for i, e in enumerate(examples):
        groups.setdefault(e.conversation or e.id, []).append(i)
    ordered = sorted(groups, key=lambda g: _bucket(g, seed))
    target = max(min_holdout, int(len(examples) * holdout_frac))
    hold_idx: set[int] = set()
    for g in ordered:
        if len(hold_idx) >= target:
            break
        if len(hold_idx) + len(groups[g]) > 2 * target:
            continue  # a huge session must not swallow the hold-out, not even as the first pick
        hold_idx.update(groups[g])
    if not hold_idx and ordered:  # nothing fits: the smallest group (first in hash order on ties)
        hold_idx.update(groups[min(ordered, key=lambda g: len(groups[g]))])
    hold_refs = {r for i in hold_idx for r in examples[i].source_ref}
    # context overlap guard: drop from train anything that shares a source record with hold-out
    train = [e for i, e in enumerate(examples) if i not in hold_idx and not (set(e.source_ref) & hold_refs)]
    hold = [examples[i] for i in sorted(hold_idx)]
    return train, hold
