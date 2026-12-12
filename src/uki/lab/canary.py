"""Teacher-forced canary exposure for a causal LM (lab-only; scorer for `uki.eval.exposure`)."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import torch

from uki.eval.exposure import ExposureResult, decoys_like, exposure
from uki.lab.device import model_device
from uki.train.masking import Encode


@torch.inference_mode()
def value_nll(model: Any, encode: Encode, context: str, values: Sequence[str], pad_id: int = 0, batch: int = 16) -> list[float]:
    """Total NLL (nats) of each value's tokens given the shared context text."""
    model.eval()
    head = encode(context)
    out: list[float] = []
    for i in range(0, len(values), batch):
        seqs = [(head + encode(v), len(encode(v))) for v in values[i : i + batch]]
        width = max(len(s) for s, _ in seqs)
        dev = model_device(model)
        ids = torch.tensor([s + [pad_id] * (width - len(s)) for s, _ in seqs], device=dev)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s, _ in seqs], device=dev)
        logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
        for r, (s, _k) in enumerate(seqs):
            pos = torch.arange(len(head) - 1, len(s) - 1, device=dev)
            out.append(float(-logp[r, pos, torch.tensor(s[len(head) :], device=dev)].sum()))
    return out


def canary_exposure(
    model: Any, encode: Encode, items: Sequence[tuple[str, str]], n_decoys: int = 64, seed: int = 42, pad_id: int = 0
) -> list[ExposureResult]:
    """items = (context text that precedes the secret, secret value). One ExposureResult per item."""
    rng = random.Random(seed)  # noqa: S311 - decoy sampling, not crypto
    results = []
    for context, value in items:
        decoys = decoys_like(value, n_decoys, rng)
        nll = value_nll(model, encode, context, [value, *decoys], pad_id)
        results.append(exposure(nll[0], nll[1:]))
    return results
