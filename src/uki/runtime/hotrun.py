"""A "hot run" (ADR-0014): wall-clock time at or above the hot level, where cool dips shorter than `cool_break_s` do
not end the run and contiguous heat never does. One definition, used offline by the Gate 2 analyzer and online by the
thermal governor, so the governor can stop a run before the gate would count it as overheating.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_COOL_BREAK_S = 300.0  # mirrors configs/gate2_criteria.yaml min_cool_break_min [PROPOSAL]


def _check(cool_break_s: float) -> None:
    if not cool_break_s >= 0:
        raise ValueError("cool_break_s must be >= 0")


def longest_hot_run_s(intervals: Iterable[tuple[float, float, bool]], cool_break_s: float) -> float:
    """Offline: intervals [start, end) with a hot flag, in time order -> longest hot run in seconds."""
    _check(cool_break_s)
    best, run_start, last_hot_end = 0.0, None, None
    for a, b, hot in intervals:
        if not hot:
            continue
        gap = 0.0 if last_hot_end is None else a - last_hot_end
        if run_start is None or (gap > 0 and gap >= cool_break_s):
            run_start = a
        last_hot_end = b
        best = max(best, b - run_start)
    return best


@dataclass(frozen=True)
class HotRun:
    """Online tracker over point readings; immutable, `update` returns a new tracker."""

    run_start_s: float | None = None
    cool_since_s: float | None = None  # first cool reading after the last hot one

    @staticmethod
    def start() -> HotRun:
        return HotRun()

    def update(self, hot: bool, now: float, cool_break_s: float = DEFAULT_COOL_BREAK_S) -> HotRun:
        _check(cool_break_s)
        if not hot:
            if self.run_start_s is not None and self.cool_since_s is None:
                return HotRun(self.run_start_s, now)
            return self
        gap = 0.0 if self.cool_since_s is None else now - self.cool_since_s
        if self.run_start_s is None or (gap > 0 and gap >= cool_break_s):
            return HotRun(now, None)
        return HotRun(self.run_start_s, None)

    def run_s(self, now: float) -> float:
        """Length of the current hot run at `now` (0 while cool)."""
        if self.run_start_s is None or self.cool_since_s is not None:
            return 0.0
        return now - self.run_start_s
