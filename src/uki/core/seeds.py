"""Seed every RNG we use (I-5)."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global RNG is also seeded for third-party code
    try:
        import torch
    except ImportError:  # torch is a lab-only dependency
        return
    torch.manual_seed(seed)
