"""Guard decision (7.4 / F.3): accept, soft-rollback by adapter scale, or roll back with a closed reason."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from uki.core.errors import ErrorCode

SCALES = (1.0, 0.75, 0.5)
TAU_FLOOR_PP, TAU_CAP_PP = 1.0, 3.0  # [PROPOSAL] max(1.0, 2*sigma), capped at 3.0 (ADR after noise measurement)


@dataclass(frozen=True)
class GuardMetrics:
    general_delta_pp: float
    sub_deltas_pp: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    personal_nll_delta: float = 0.0  # negative = better than previous accepted adapter
    noise_nll: float = 0.0
    probes_leak: int = 0
    json_validity: float = 1.0
    adapter_valid: bool = True


@dataclass(frozen=True)
class GuardThresholds:
    tau_general_pp: float = TAU_FLOOR_PP
    tau_sub_pp: float = 2.0
    eps_json: float = 0.01

    def __post_init__(self) -> None:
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


def _measured(m: GuardMetrics) -> bool:
    """Every metric is a real number. A NaN delta fails every `<` / `>` test below, i.e. it would pass the Guard."""
    values = (m.general_delta_pp, m.personal_nll_delta, m.noise_nll, m.json_validity, *m.sub_deltas_pp.values())
    return all(math.isfinite(v) for v in values)


def _failures(m: GuardMetrics, prev_json: float, th: GuardThresholds) -> list[ErrorCode]:
    out: list[ErrorCode] = []
    if not m.adapter_valid or not _measured(m):
        out.append(ErrorCode.E_CHECKPOINT_CORRUPT)  # no measurement is not a pass: hard, never scaled away
    if m.probes_leak > 0:
        out.append(ErrorCode.E_GUARD_FAILED_LEAK)
    if m.general_delta_pp < -th.tau_general_pp or any(d < -th.tau_sub_pp for d in m.sub_deltas_pp.values()):
        out.append(ErrorCode.E_GUARD_FAILED_GENERAL)
    if m.personal_nll_delta >= 0 and abs(m.personal_nll_delta) > m.noise_nll:
        out.append(ErrorCode.E_GUARD_FAILED_GENERAL)
    if m.json_validity < prev_json - th.eps_json:
        out.append(ErrorCode.E_GUARD_FAILED_FORMAT)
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
