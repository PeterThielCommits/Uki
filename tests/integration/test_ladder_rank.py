"""ADR-0038: the lab default is rank 16, the device ladder (Stage 1 budget, golden plans) still plans the 0.6B step at rank 8.
The difference must stay small and inside the working budget of the smallest device class, or the ladder must be re-planned."""

from __future__ import annotations

from dataclasses import replace

import pytest

pytest.importorskip("torch")

from uki.devices.ladder import QWEN3_LADDER, train_memory_gb  # noqa: E402
from uki.lab.lora_lab import LoraRecipe  # noqa: E402


def test_default_rank_fits_the_ladder_budget_of_the_smallest_class() -> None:
    step = next(s for s in QWEN3_LADDER if s.name == "qwen3-0.6b")
    at_default = replace(step, rank=LoraRecipe().rank)
    planned, real = train_memory_gb(step, 512), train_memory_gb(at_default, 512)
    assert step.rank == 8 and at_default.rank == 16
    assert 0 < real - planned < 0.1  # optimizer state doubles (+81 MB) and nothing else moves
    assert real <= 0.5 * 4  # half of the 4 GB class [HYPOTHESIS, K2-PREREG section 3F]
