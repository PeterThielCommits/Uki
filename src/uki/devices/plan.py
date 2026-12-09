"""PlanSolver (section 5.3): deterministic choice of mode / ladder step / seq for one night.

Never trains locally on an unmeasured step (no train_tps) — conservative by construction (I-7).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from uki.devices.ladder import ModelStep, train_memory_gb
from uki.devices.profile import DeviceProfile

MEM_HEADROOM = 0.85  # plan may use at most 85% of the process budget (5.3)
CONSERVATIVE_BUDGET_FRACTION = 0.25  # unmeasured process budget => 25% of RAM [PROPOSAL, ADR-0010]
CONSERVATIVE_SUSTAINED = 0.5  # unmeasured 6 h sustained ratio [PROPOSAL, ADR-0010]
SEQ_OPTIONS = (512, 256)  # fallback ladder rung 2: shorter seq
TOKENS_EPS = 1e-6  # tokens = floor(x + eps): robust to float multiplication order in device ports (golden)

Mode = Literal["train_local", "companion", "rag_skills_only"]
Execution = Literal["background", "night_mode"]  # night_mode = GO-NIGHT-MODE (8.5): app on screen, on charger


@dataclass(frozen=True)
class NightWindow:
    """Time budget of a night, minutes (8.8). Guard is never cut; train absorbs the squeeze."""

    window_min: int = 360
    prep_min: int = 30
    guard_min: int = 30
    finalize_min: int = 10
    reserve_min: int = 20

    def __post_init__(self) -> None:
        if min(self.window_min, self.prep_min, self.guard_min, self.finalize_min, self.reserve_min) < 0:
            raise ValueError("negative minutes")
        if self.train_minutes <= 0:
            raise ValueError("window leaves no training time")

    @property
    def train_minutes(self) -> int:
        return self.window_min - self.prep_min - self.guard_min - self.finalize_min - self.reserve_min

    @property
    def train_seconds(self) -> int:
        return self.train_minutes * 60


@dataclass(frozen=True)
class NightPlan:
    mode: Mode
    step: str | None = None
    seq: int | None = None
    tokens_per_night: int = 0
    train_mem_gb: float | None = None
    rejected: tuple[str, ...] = ()  # "<step>:<why>" for the report (no user data)
    execution: Execution | None = None  # only for train_local


def _budget_gb(p: DeviceProfile) -> float:
    if p.memory.process_budget_gb is not None:
        return p.memory.process_budget_gb
    return p.memory.ram_gb * CONSERVATIVE_BUDGET_FRACTION


def solve(
    profile: DeviceProfile,
    ladder: Sequence[ModelStep],
    window: NightWindow,
    duty: float,
    min_tokens: int,
    companion_available: bool,
) -> NightPlan:
    if not 0 < duty <= 1:
        raise ValueError("duty must be in (0, 1]")
    limit = _budget_gb(profile) * MEM_HEADROOM
    sustained = profile.measured.sustained_ratio_6h or CONSERVATIVE_SUSTAINED
    rejected: list[str] = []
    for step in ladder:
        tps = profile.measured.train_tps.get(step.name)
        if tps is None or tps <= 0:
            rejected.append(f"{step.name}:{'unmeasured' if tps is None else 'zero_tps'}")
            continue
        # floor with a 1e-6 guard: 5.0*0.8*0.6*16200 = 699839.99… in IEEE order; ports may multiply in any order
        tokens = math.floor(tps * sustained * duty * window.train_seconds + TOKENS_EPS)
        if tokens < min_tokens:
            rejected.append(f"{step.name}:tokens")
            continue
        for seq in SEQ_OPTIONS:
            mem = train_memory_gb(step, seq)
            if mem <= limit:
                # background only when S-0 measured GPU training in background; otherwise the honest default is
                # night mode (foreground on charger), shown to the user as such (5.6: mode visible in the API)
                execution: Execution = "background" if profile.measured.background_gpu is True else "night_mode"
                return NightPlan("train_local", step.name, seq, tokens, round(mem, 3), tuple(rejected), execution)
        rejected.append(f"{step.name}:memory")
    mode: Mode = "companion" if companion_available else "rag_skills_only"
    return NightPlan(mode, rejected=tuple(rejected))
