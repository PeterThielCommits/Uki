"""Lab compute device (lab-only). CPU unless ``UKI_DEVICE`` says otherwise, so every committed CPU run reproduces.

``UKI_DEVICE=cuda`` (Kaggle T4) moves a loaded model and its batches to the GPU; nothing else in the lab changes.
Numbers measured on different devices are never mixed in one comparison (fp32 sums differ in the last digits).
"""

from __future__ import annotations

import os
from typing import Any

import torch


def lab_device() -> torch.device:
    name = os.environ.get("UKI_DEVICE", "cpu").strip().lower() or "cpu"
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("UKI_DEVICE=cuda but CUDA is not available")
    return dev


def model_device(model: Any) -> torch.device:
    """Device of the model's first parameter (a PEFT wrapper is looked through by `parameters()`)."""
    return next(model.parameters()).device


def to_model(model: Any, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    dev = model_device(model)
    return tuple(t.to(dev) for t in tensors)
