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


def folds_by_conversation(
    examples: Sequence[Example], k: int, seed: int, always_train: Sequence[Example] = (), by_message: bool = False
) -> list[tuple[list[Example], list[Example]]]:
    """K-fold over whole conversations: every example is held out exactly once (ADR-0030).

    One hold-out of 5 examples cannot tell a style gain from luck; k folds put all of `examples` through a hold-out
    while each fold's model still never sees its own conversation. A conversation is never split across folds, and a
    fold's train drops anything sharing a source record with its hold-out (the same context guard as above).
    `always_train` (documents: knowledge pairs) never serve as hold-out and join every fold's train, minus overlaps.
    Groups go largest-first to the emptiest fold (ties by seeded hash), so fold sizes stay as even as groups allow.

    `by_message=True` groups by the owner's source message instead (continuation pieces of one long post stay
    together). It is for exports with few conversations, where k folds by conversation are impossible: the context
    guard then does the separating, dropping from train every example whose window reaches a held-out message, which
    removes the neighbours of the held-out text (a buffer of the context window on each side) but not the same
    author's wider habits: the estimate is less strict than by conversation, and says so in its name.
    """
    groups: dict[str, list[int]] = {}
    for i, e in enumerate(examples):
        groups.setdefault(e.source_ref[-1] if by_message else (e.conversation or e.id), []).append(i)
    if not 2 <= k <= len(groups):
        raise ValueError(f"k must be in [2, {len(groups)}] (number of conversations), got {k}")
    fold_idx: list[list[int]] = [[] for _ in range(k)]
    for g in sorted(groups, key=lambda g: (-len(groups[g]), _bucket(g, seed), g)):
        emptiest = min(range(k), key=lambda f: (len(fold_idx[f]), _bucket(f"fold{f}:{g}", seed)))
        fold_idx[emptiest].extend(groups[g])
    out: list[tuple[list[Example], list[Example]]] = []
    for f in range(k):
        hold_set = set(fold_idx[f])
        hold = [examples[i] for i in sorted(hold_set)]
        hold_refs = {r for e in hold for r in e.source_ref}
        train = [e for i, e in enumerate(examples) if i not in hold_set and not (set(e.source_ref) & hold_refs)]
        train += [e for e in always_train if not (set(e.source_ref) & hold_refs)]
        out.append((train, hold))
    return out
