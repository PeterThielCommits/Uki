"""Chunk runner (8.6): a short resumable training chunk that may be killed at any moment.

Before every step the stop condition (PowerPolicy + governor pause) is consulted; on stop, timer or chunk end the
full backend state is checkpointed atomically. Losses are keyed by global step so a replayed step must reproduce
exactly the same value (chaos-resume test).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from uki.core.errors import ErrorCode
from uki.runtime.checkpoint import CheckpointStore, TrainState


class TrainBackend(Protocol):
    @property
    def global_step(self) -> int: ...
    @property
    def tokens_seen(self) -> int: ...
    def step(self) -> float: ...
    def snapshot(self) -> Mapping[str, bytes]: ...
    def restore(self, files: Mapping[str, bytes]) -> None: ...


@dataclass(frozen=True)
class ChunkLimits:
    max_steps: int
    max_seconds: float
    checkpoint_every_s: float

    def __post_init__(self) -> None:
        if self.max_steps <= 0 or self.max_seconds <= 0 or self.checkpoint_every_s <= 0:
            raise ValueError("ChunkLimits must be positive")


@dataclass(frozen=True)
class ChunkResult:
    steps_done: int
    losses: Mapping[int, float]  # global_step (after the step) -> loss
    stopped_by: ErrorCode | None
    saved_step: int


def _save(be: TrainBackend, store: CheckpointStore, hashes: Mapping[str, str]) -> int:
    store.save(TrainState(be.global_step, be.tokens_seen, dict(hashes)), be.snapshot())
    return be.global_step


def run_chunk(
    be: TrainBackend,
    store: CheckpointStore,
    hashes: Mapping[str, str],
    limits: ChunkLimits,
    clock: Callable[[], float],
    should_stop: Callable[[], ErrorCode | None],
) -> ChunkResult:
    start = last_save = clock()
    losses: dict[int, float] = {}
    stopped: ErrorCode | None = None
    done = 0
    while done < limits.max_steps:
        stopped = should_stop()
        if stopped is not None or clock() - start >= limits.max_seconds:
            break
        losses[be.global_step + 1] = be.step()
        done += 1
        if clock() - last_save >= limits.checkpoint_every_s:
            _save(be, store, hashes)
            last_save = clock()
    return ChunkResult(done, losses, stopped, _save(be, store, hashes))
