"""Lab LoRA trainer (PyTorch + PEFT, CPU-capable). Recipe defaults follow section 8.3 [HYPOTHESIS].

Lab-only: this module is never shipped to a device (the device runtimes are separate backends, Stage 2).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from safetensors.torch import save_file

from uki.core.seeds import seed_everything
from uki.dataset.types import Example
from uki.lab.data import CACHE
from uki.lab.device import lab_device, model_device
from uki.lab.families import LoraTargets, lora_targets
from uki.train.masking import IGNORE, ChatTemplate, Encode, batch_pad, encode_example


@dataclass(frozen=True)
class LoraRecipe:
    """K1 recipe (ADR-0038): all projections, rank 16, alpha 2*rank, lr 3e-4. `legacy()` is the pre-K1 lr 1e-4 (same rank 16)."""

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 3e-4
    epochs: int = 1
    micro_batch: int = 1
    grad_accum: int = 8
    max_len: int = 512
    warmup_frac: float = 0.03
    clip: float = 1.0
    seed: int = 42
    targets: tuple[str, ...] = ()  # empty: every decoder attention/MLP projection of this model (uki.lab.families)
    max_steps: int | None = None  # optimizer steps cap (token-budget experiments)

    @classmethod
    def legacy(cls, **kw: Any) -> LoraRecipe:
        """The defaults before K1 (rank 16, alpha 32, lr 1e-4): keeps the W3/W6 reports reproducible."""
        return cls(**{"rank": 16, "alpha": 32, "lr": 1e-4, **kw})

    def __post_init__(self) -> None:
        positive = {"rank": self.rank, "alpha": self.alpha, "micro_batch": self.micro_batch,
                    "grad_accum": self.grad_accum, "epochs": self.epochs, "max_len": self.max_len}  # fmt: skip
        bad = [k for k, v in positive.items() if v <= 0]
        if self.max_steps is not None and self.max_steps <= 0:
            bad.append("max_steps")
        if not 0 <= self.warmup_frac < 1:
            bad.append("warmup_frac")
        if bad:
            raise ValueError(f"invalid LoraRecipe fields: {sorted(bad)}")


@dataclass(frozen=True)
class TrainResult:
    model: Any
    losses: tuple[float, ...]
    steps: int
    tokens_trained: int
    targets: LoraTargets | None = None  # resolved automatically when the recipe names none


def _rows(
    examples: Sequence[Example], encode: Encode, tpl: ChatTemplate, max_len: int
) -> list[tuple[list[int], list[int]]]:
    out = []
    for e in examples:
        r = encode_example(e, encode, tpl, max_len)
        if r is not None:
            out.append(r)
    return out


def _lr_at(step: int, total: int, base: float, warmup: float) -> float:
    w = max(1, int(total * warmup))
    if step < w:
        return base * (step + 1) / w
    return base * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def _tensors(
    rows: Sequence[tuple[list[int], list[int]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids, labels, mask = batch_pad(rows, pad_id)
    return torch.tensor(ids), torch.tensor(labels), torch.tensor(mask)


def batch_loss(model: Any, rows: Sequence[tuple[list[int], list[int]]], pad_id: int) -> tuple[torch.Tensor, int]:
    """Summed next-token cross-entropy over target tokens and their count.

    Only the positions that predict a target token are projected through the LM head and upcast to fp32 (HF
    `logits_to_keep`): with a 150k vocabulary the full fp32 logits of a 512-token row are ~300 MB, most of them
    for the prompt, which carries no loss. The loss is the same sum as over the full logits."""
    ids, labels, mask = _tensors(rows, pad_id)
    dev = model_device(model)
    # Labels are already on CPU. Resolve dynamic indices here to avoid synchronizing CUDA for nonzero and count.
    target = labels[:, 1:]
    valid = target != IGNORE
    n = int(valid.sum())
    if n == 0:
        return torch.zeros((), device=dev, requires_grad=torch.is_grad_enabled()), 0
    scored = valid.any(dim=0).nonzero().squeeze(1)
    tgt = target.index_select(1, scored).to(dev)
    logits = _scored_logits(model, ids.to(dev), mask.to(dev), scored.to(dev))
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=IGNORE, reduction="sum"
    )
    return loss, n


def _scored_logits(model: Any, ids: torch.Tensor, mask: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    """Logits at the `scored` sequence positions only; the full logits, sliced, for a model without `logits_to_keep`."""
    try:
        logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=scored).logits
        if logits.size(1) == scored.numel():
            return logits
    except TypeError:  # an older or custom forward without the argument
        pass
    return model(input_ids=ids, attention_mask=mask).logits[:, scored]


def load_base(model_id: str, revision: str, dtype: Any) -> Any:
    """Any candidate as a causal LM. Multimodal checkpoints (Gemma 4, Ministral 3, Qwen3.5) that AutoModelForCausalLM
    rejects load with their vision/audio towers, which LoRA never targets (uki.lab.families.lora_targets)."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, cache_dir=CACHE, dtype=dtype)
    except (ValueError, KeyError):
        model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision, cache_dir=CACHE, dtype=dtype)
    return model.to(lab_device())


def linear_module_names(model: Any) -> list[str]:
    return [name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)]


def train_lora(
    model: Any,
    examples: Sequence[Example],
    encode: Encode,
    tpl: ChatTemplate,
    recipe: LoraRecipe,
    pad_id: int,
    on_step: Callable[[int, Any], None] | None = None,
) -> TrainResult:
    """`on_step(step, peft_model)` runs after every optimizer step (1-based) with the model in train mode; the callback
    must leave it as it found it (an evaluation switches to eval and back). Used for compute-vs-quality curves."""
    seed_everything(recipe.seed)
    auto = None if recipe.targets else lora_targets(linear_module_names(model))
    cfg = LoraConfig(
        r=recipe.rank,
        lora_alpha=recipe.alpha,
        lora_dropout=recipe.dropout,
        target_modules=list(recipe.targets or auto.modules),  # type: ignore[union-attr]
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, cfg)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # fp32 LoRA master weights (8.3); stays on the model's device
    opt = torch.optim.AdamW(params, lr=recipe.lr, betas=(0.9, 0.999), weight_decay=0.0)
    rows = _rows(examples, encode, tpl, recipe.max_len)
    if not rows:
        raise ValueError("no trainable examples after encoding")
    rng = random.Random(recipe.seed)  # noqa: S311 - data shuffling, not crypto
    per_step = recipe.micro_batch * recipe.grad_accum
    steps_per_epoch = math.ceil(len(rows) / per_step)  # the short last chunk is trained too
    total = (
        steps_per_epoch * recipe.epochs
        if recipe.max_steps is None
        else min(recipe.max_steps, steps_per_epoch * recipe.epochs)
    )
    losses: list[float] = []
    tokens = step = 0
    peft_model.train()
    for _ in range(recipe.epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        for s in range(steps_per_epoch):
            if step >= total:
                break
            chunk = order[s * per_step : (s + 1) * per_step]
            micro = [chunk[i : i + recipe.micro_batch] for i in range(0, len(chunk), recipe.micro_batch)]
            n_tokens = sum(sum(1 for y in rows[i][1][1:] if y != IGNORE) for i in chunk)
            micro_losses = []
            for mb in micro:
                loss, _ = batch_loss(peft_model, [rows[i] for i in mb], pad_id)
                (loss / max(n_tokens, 1)).backward()
                micro_losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, recipe.clip)
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, recipe.lr, recipe.warmup_frac)
            opt.step()
            opt.zero_grad(set_to_none=True)
            # One device-to-host transfer per optimizer step, preserving Python summation order.
            losses.append(sum(torch.stack(micro_losses).tolist()) / max(n_tokens, 1))
            tokens += n_tokens
            step += 1
            if on_step is not None:
                on_step(step, peft_model)
                peft_model.train()
    peft_model.eval()
    return TrainResult(peft_model, tuple(losses), step, tokens, auto)


@torch.inference_mode()
def evaluate_nll(
    model: Any,
    examples: Sequence[Example],
    encode: Encode,
    tpl: ChatTemplate,
    max_len: int,
    batch: int = 4,
    pad_id: int = 0,
) -> float:
    """Mean negative log-likelihood per trainable (target) token."""
    model.eval()
    rows = _rows(examples, encode, tpl, max_len)
    total = n_tok = 0.0
    for i in range(0, len(rows), batch):
        loss, n = batch_loss(model, rows[i : i + batch], pad_id)
        total += float(loss)
        n_tok += n
    if n_tok == 0:
        raise ValueError("no scorable examples: nothing to measure NLL on")
    return total / n_tok


def set_adapter_scale(model: Any, scale: float) -> None:
    """Scale the LoRA contribution (soft rollback, 7.4): effective delta = scale * (alpha/r) * B@A."""
    for module in model.modules():
        scaling = getattr(module, "scaling", None)
        if isinstance(scaling, dict) and hasattr(module, "lora_A"):
            if not hasattr(module, "_uki_base_scaling"):
                module._uki_base_scaling = dict(scaling)  # noqa: SLF001
            for name, base in module._uki_base_scaling.items():  # noqa: SLF001
                scaling[name] = base * scale


def save_adapter(model: Any, path: Path, header: dict[str, str]) -> Path:
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    if not state or any(not torch.isfinite(t).all() for t in state.values()):
        raise ValueError("missing or non-finite LoRA weights")
    metadata = {**header, "format_version": "1"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / "adapter.safetensors"
        save_file(state, str(candidate), metadata=metadata)
        with safe_open(candidate, framework="pt", device="cpu") as stored:
            if stored.metadata() != metadata or set(stored.keys()) != set(state):
                raise ValueError("adapter metadata or tensor names changed during export")
            for name, tensor in state.items():
                restored = stored.get_tensor(name)
                if restored.dtype != tensor.dtype or not torch.equal(restored, tensor):
                    raise ValueError("adapter tensor changed during export")
        candidate.replace(path)
    return path


__all__ = ["LoraRecipe", "PeftModel", "TrainResult", "batch_loss", "evaluate_nll", "save_adapter", "set_adapter_scale", "train_lora"]
