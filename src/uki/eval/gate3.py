"""Gate 3 analysis (TZ Stage 3): "40% came back after a week" on the beta, pre-registered (docs/ml/PREREG-GATE3.md).

Input is a counts-only event log (`schemas/beta_event.v1.json`): a pseudonymous tester id, a day offset from that
tester's install, and a closed event name. No text, no clock time, no device ids, nothing the analysis could leak.

Primary metric (fixed before any data): share of eligible testers with at least one `open` on days 7–13 after
install ("came back in the second week"). Eligible: installed, and observed for ≥ 14 days at the cutoff. Recommendation
PASS needs n ≥ 100 eligible testers AND a point estimate ≥ 0.40; the Wilson 95% CI is always reported, and a lower
bound below 0.40 is flagged as borderline. A recommendation is not a signature: only the product owner signs Gate 3.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from uki.core.errors import ErrorCode, UkiError
from uki.eval.stats import wilson

EVENTS = ("install", "open", "import", "ask", "night_completed", "before_after_view", "forget")
_TESTER = re.compile(r"t_[0-9a-f]{16}")
THRESHOLD, MIN_TESTERS, WEEK2 = 0.40, 100, range(7, 14)
MAX_DAY = 365


@dataclass(frozen=True)
class Event:
    tester: str
    day: int
    event: str

    def __post_init__(self) -> None:
        if not (isinstance(self.tester, str) and _TESTER.fullmatch(self.tester)):
            raise UkiError(ErrorCode.E_SCHEMA_INVALID)
        if not (isinstance(self.day, int) and not isinstance(self.day, bool) and 0 <= self.day <= MAX_DAY):
            raise UkiError(ErrorCode.E_SCHEMA_INVALID)
        if self.event not in EVENTS:
            raise UkiError(ErrorCode.E_SCHEMA_INVALID)


@dataclass(frozen=True)
class Gate3Result:
    recommendation: Literal["PASS", "FAIL", "NOT_MEASURED"]
    eligible: int
    returned_week2: int
    rate: float | None
    ci95: tuple[float, float] | None
    borderline: bool
    curve: Mapping[int, float] = field(default_factory=dict)  # day → share of eligible testers active that day
    funnel: Mapping[str, int] = field(default_factory=dict)  # testers who ever reached each step
    by_night: Mapping[str, tuple[int, int]] = field(default_factory=dict)  # exploratory: (returned, n) per segment


def parse_events(rows: Iterable[Mapping[str, Any]]) -> tuple[Event, ...]:
    out = []
    for r in rows:
        if not isinstance(r, Mapping) or set(r) != {"tester", "day", "event"}:
            raise UkiError(ErrorCode.E_SCHEMA_INVALID)
        out.append(Event(r["tester"], r["day"], r["event"]))
    return tuple(out)


def analyze(events: Iterable[Event], observed_days: Mapping[str, int]) -> Gate3Result:
    """`observed_days[tester]` = full days since that tester's install at the cutoff (from the backend, not the app)."""
    by: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for e in events:
        by[e.tester][e.event].add(e.day)
    installed = [t for t in sorted(by) if 0 in by[t]["install"]]
    eligible = [t for t in installed if observed_days.get(t, -1) >= 14]
    funnel = {step: sum(1 for t in installed if by[t][step]) for step in EVENTS}
    if not eligible:
        return Gate3Result("NOT_MEASURED", 0, 0, None, None, False, {}, funnel, {})
    back = [t for t in eligible if by[t]["open"] & set(WEEK2)]
    rate = len(back) / len(eligible)
    lo, hi = wilson(len(back), len(eligible))
    rec: Literal["PASS", "FAIL", "NOT_MEASURED"]
    rec = "NOT_MEASURED" if len(eligible) < MIN_TESTERS else "PASS" if rate >= THRESHOLD else "FAIL"
    curve = {d: round(sum(1 for t in eligible if d in by[t]["open"]) / len(eligible), 6) for d in range(1, 14)}
    seg: dict[str, tuple[int, int]] = {}
    for name, members in (("night_by_day7", [t for t in eligible if any(d < 7 for d in by[t]["night_completed"])]),
                          ("no_night_by_day7", [t for t in eligible if not any(d < 7 for d in by[t]["night_completed"])])):  # fmt: skip
        seg[name] = (sum(1 for t in members if t in set(back)), len(members))
    return Gate3Result(rec, len(eligible), len(back), round(rate, 6), (round(lo, 6), round(hi, 6)),
                       lo < THRESHOLD <= hi, curve, funnel, seg)  # fmt: skip
