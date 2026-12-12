"""Lab TrainBackend over PyTorch + PEFT LoRA (CPU). Implements uki.runtime.chunk.TrainBackend.

Determinism: the batch and the dropout RNG of step t are pure functions of (seed, t), so the backend needs no
data cursor or RNG state beyond `global_step`; snapshot = LoRA weights + AdamW state (safetensors, no pickle) + step,
tokens and lr in a sorted `meta.json`, so equal states give equal bytes in any process. All seeding happens inside `torch.random.fork_rng`, so the caller's global RNG is never touched.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load as st_load
from safetensors.torch import save as st_save

from uki.lab.device import model_device
from uki.lab.families import lora_targets
from uki.lab.lora_lab import linear_module_names


class TorchLoraBackend:
    def __init__(self, model: Any, rows: Sequence[Sequence[int]], *, rank: int = 8, lr: float = 1e-4,
                 batch: int = 2, seed: int = 42) -> None:  # fmt: skip
        targets = lora_targets(linear_module_names(model)).modules  # every decoder projection, any family
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=list(targets))  # fmt: skip
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = get_peft_model(model, cfg)
        self.params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        for p in self.params.values():
            p.data = p.data.float()
        self.opt = torch.optim.AdamW(list(self.params.values()), lr=lr, weight_decay=0.0)
        self.rows, self.batch, self.seed = [list(r) for r in rows], batch, seed
        self._step = 0
        self._tokens = 0

    @property
    def global_step(self) -> int:
        return self._step

    @property
    def tokens_seen(self) -> int:
        return self._tokens

    def _batch(self, t: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + t)
        idx = torch.randperm(len(self.rows), generator=g)[: self.batch].tolist()
        return torch.tensor([self.rows[i] for i in idx])

    def step(self) -> float:
        t = self._step + 1
        ids = self._batch(t).to(model_device(self.model))
        self.model.train()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed * 7_919 + t)  # dropout RNG = f(seed, t)
            loss = self.model(input_ids=ids, labels=ids).loss
            loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._step, self._tokens = t, self._tokens + int(ids.numel())
        return float(loss.detach())

    def snapshot(self) -> Mapping[str, bytes]:
        adapter = {n: p.detach().contiguous() for n, p in self.params.items()}
        names = list(self.params)
        opt_t: dict[str, torch.Tensor] = {}
        steps: dict[str, float] = {}
        for i, n in enumerate(names):
            s = self.opt.state.get(self.params[n], {})
            if s:
                opt_t[f"{i}.exp_avg"], opt_t[f"{i}.exp_avg_sq"] = s["exp_avg"], s["exp_avg_sq"]
                steps[str(i)] = float(s["step"])
        meta = {"step": str(self._step), "tokens": str(self._tokens), "opt_steps": json.dumps(steps),
                "lr": repr(float(self.opt.param_groups[0]["lr"]))}  # constant lr today; a schedule must resume too
        # metadata lives in its own sorted JSON: safetensors writes `__metadata__` keys in hash order, so the same state
        # would give different bytes in different processes and a resumed adapter would not hash like an unbroken one
        return {"adapter.safetensors": st_save(adapter), "opt_state.safetensors": st_save(opt_t or {"_": torch.zeros(1)}),
                "meta.json": json.dumps(meta, sort_keys=True).encode("utf-8")}

    def restore(self, files: Mapping[str, bytes]) -> None:
        adapter = st_load(files["adapter.safetensors"])
        meta = json.loads(files["meta.json"]) if "meta.json" in files else _metadata(files["adapter.safetensors"])
        opt_t = st_load(files["opt_state.safetensors"])
        names = list(self.params)
        if set(adapter) != set(names):
            raise ValueError("adapter tensors do not match this model's LoRA parameters")
        if float(meta.get("lr", "nan")) != float(self.opt.param_groups[0]["lr"]):
            raise ValueError("snapshot learning rate differs from this backend's schedule")
        with torch.no_grad():
            for n in names:
                self.params[n].copy_(adapter[n])
        steps = json.loads(meta["opt_steps"])
        self.opt.state.clear()
        for i, n in enumerate(names):
            if str(i) in steps:
                self.opt.state[self.params[n]] = {"step": torch.tensor(steps[str(i)]),
                                                  "exp_avg": opt_t[f"{i}.exp_avg"].clone(),
                                                  "exp_avg_sq": opt_t[f"{i}.exp_avg_sq"].clone()}  # fmt: skip
        self._step, self._tokens = int(meta["step"]), int(meta["tokens"])


def _metadata(blob: bytes) -> dict[str, str]:
    n = int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8 : 8 + n])
    return dict(header.get("__metadata__", {}))
