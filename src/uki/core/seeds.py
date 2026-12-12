"""Seed every RNG we use (I-5).

PYTHONHASHSEED is read once, when the interpreter starts: setting it here cannot change str hashing (set / dict order
of strings) of the running process, only of child processes started afterwards. Reproducible runs therefore start
the interpreter with it set: `make bench` does (PYTHONHASHSEED=$(SEED)).
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    """Seed random, numpy and torch (if installed) in this process; PYTHONHASHSEED is exported for child processes
    only (see module docstring). The seed is checked first, so a bad one leaves every RNG untouched."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(f"seed must be an int in [0, 2**32), got {seed!r}")
    os.environ["PYTHONHASHSEED"] = str(seed)  # children only: this interpreter's hash seed is already fixed
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global RNG is also seeded for third-party code
    try:
        import torch
    except ImportError:  # torch is a lab-only dependency
        return
    torch.manual_seed(seed)
