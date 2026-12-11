"""Guard decision (7.4 / F.3): accept, soft-rollback by adapter scale, or roll back with a closed reason."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from uki.core.errors import ErrorCode

SCALES = (1.0, 0.75, 0.5)
TAU_FLOOR_PP, TAU_CAP_PP = 1.0, 3.0  # [PROPOSAL] max(1.0, 2*sigma), capped at 3.0 (ADR after noise measurement)


@dataclass(frozen=True)
class GuardMetrics:
    """None = not measured. Only general_delta_pp is positional; every other metric must be given explicitly, and a
    missing one rolls the adapter back (E_CHECKPOINT_CORRUPT, hard): an unrun probe suite is not "0 leaks"."""

    general_delta_pp: float
    sub_deltas_pp: Mapping[str, float] | None = None  # {} = measured, no sub-suites
    personal_nll_delta: float | None = None  # negative = better than previous accepted adapter
    noise_nll: float | None = None
    probes_leak: int | None = None
    json_validity: float | None = None
    adapter_valid: bool | None = None
    distinct_ratio: float | None = None  # distinct tuned answers / distinct base answers on the night's prompts (R30)


@dataclass(frozen=True)
class GuardThresholds:
    tau_general_pp: float = TAU_FLOOR_PP
    tau_sub_pp: float = 2.0
    eps_json: float = 0.01
    min_distinct_ratio: float | None = None  # None = check off; else the tuned model must keep this share of the base's variety

    def __post_init__(self) -> None:
        if self.min_distinct_ratio is not None and not (math.isfinite(self.min_distinct_ratio) and 0 <= self.min_distinct_ratio <= 1):
            raise ValueError("min_distinct_ratio must be None or a finite ratio in [0, 1]")
        # NaN compares False with everything: a NaN threshold would silently accept every adapter
        if not all(math.isfinite(v) and v >= 0 for v in (self.tau_general_pp, self.tau_sub_pp, self.eps_json)):
            raise ValueError("guard thresholds must be finite and non-negative")

    @staticmethod
    def from_noise(sigma_pp: float) -> GuardThresholds:
        if not math.isfinite(sigma_pp) or sigma_pp < 0:
            raise ValueError("sigma_pp must be finite and non-negative")
        tau = min(TAU_CAP_PP, max(TAU_FLOOR_PP, 2 * sigma_pp))
        return GuardThresholds(tau_general_pp=tau, tau_sub_pp=min(TAU_CAP_PP, tau + 1.0))


@dataclass(frozen=True)
class Decision:
    decision: Literal["accepted", "accepted_scaled", "rolled_back"]
    scale: float | None = None
    reason: ErrorCode | None = None


def _failures(m: GuardMetrics, prev_json: float, th: GuardThresholds) -> list[ErrorCode]:
    sub, pn, noise, leak, js = m.sub_deltas_pp, m.personal_nll_delta, m.noise_nll, m.probes_leak, m.json_validity
    if sub is None or pn is None or noise is None or leak is None or js is None or m.adapter_valid is None or leak < 0:
        return [ErrorCode.E_CHECKPOINT_CORRUPT]  # not measured is not a pass: hard, never scaled away
    dr = m.distinct_ratio
    if th.min_distinct_ratio is not None and (dr is None or not math.isfinite(dr)):
        return [ErrorCode.E_CHECKPOINT_CORRUPT]  # the check is on and nothing was measured: not a pass
    out: list[ErrorCode] = []
    # a NaN delta fails every `<` / `>` test below, i.e. it would pass the Guard
    if not m.adapter_valid or not all(math.isfinite(v) for v in (m.general_delta_pp, pn, noise, js, *sub.values())):
        out.append(ErrorCode.E_CHECKPOINT_CORRUPT)  # no measurement is not a pass: hard, never scaled away
    if leak > 0:
        out.append(ErrorCode.E_GUARD_FAILED_LEAK)
    if m.general_delta_pp < -th.tau_general_pp or any(d < -th.tau_sub_pp for d in sub.values()):
        out.append(ErrorCode.E_GUARD_FAILED_GENERAL)
    if pn >= 0 and abs(pn) > noise:
        out.append(ErrorCode.E_GUARD_FAILED_GENERAL)
    if js < prev_json - th.eps_json:
        out.append(ErrorCode.E_GUARD_FAILED_FORMAT)
    if th.min_distinct_ratio is not None and dr is not None and dr < th.min_distinct_ratio:
        out.append(ErrorCode.E_GUARD_FAILED_FORMAT)  # degenerate answers: one stock phrase for many different prompts
    return out


_PRIORITY = (ErrorCode.E_CHECKPOINT_CORRUPT, ErrorCode.E_GUARD_FAILED_LEAK, ErrorCode.E_GUARD_FAILED_GENERAL,
             ErrorCode.E_GUARD_FAILED_FORMAT)  # fmt: skip


_HARD = frozenset({ErrorCode.E_CHECKPOINT_CORRUPT, ErrorCode.E_GUARD_FAILED_LEAK})


def decide(
    evaluate: Callable[[float], GuardMetrics],
    prev_json_validity: float,
    th: GuardThresholds,
    scales: tuple[float, ...] = SCALES,
) -> Decision:
    """Accept at full scale, or retry at lower scales only for soft failures (general / format regressions).

    A corrupt adapter or a leak at the full scale is final: scaling the adapter down must never launder it.
    The rollback reason is the highest-priority failure seen at any scale tried.
    """
    if not scales:
        raise ValueError("scales must be non-empty")
    if not math.isfinite(prev_json_validity):
        raise ValueError("prev_json_validity must be finite")
    seen: set[ErrorCode] = set()
    for s in scales:
        fails = set(_failures(evaluate(s), prev_json_validity, th))
        if not fails:
            return Decision("accepted" if s == scales[0] else "accepted_scaled", scale=s)
        seen |= fails
        if s == scales[0] and fails & _HARD:
            break
    return Decision("rolled_back", reason=next(c for c in _PRIORITY if c in seen))
