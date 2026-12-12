"""ADR-0037: the 0.6B step of the ladder and the lab's default recipe must agree on the LoRA rank."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from uki.devices.ladder import QWEN3_LADDER  # noqa: E402
from uki.lab.lora_lab import LoraRecipe  # noqa: E402


def test_ladder_rank_of_qwen3_0_6b_matches_the_default_recipe() -> None:
    step = next(s for s in QWEN3_LADDER if s.name == "qwen3-0.6b")
    assert step.rank == LoraRecipe().rank == 8
