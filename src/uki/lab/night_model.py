"""A real language model in the night (lab, CPU): the TRAIN backend and the GUARD evaluator for `run_night`.

TRAIN: `MaskedLoraBackend` is the resumable PEFT LoRA backend (`TorchLoraBackend`) with the loss on the user's
replies only (the chat template's masking, `train.masking.encode_example`), right-padded batches and the same
deterministic batch order, so the chunk runner checkpoints and resumes it like any other backend.

GUARD: `NightEvaluator` measures every `GuardMetrics` field on the candidate at the requested adapter scale:
- personal_nll_delta / noise_nll: per-example NLL on the night's own hold-out (holdout.jsonl written by DATASET_DELTA),
  candidate minus base, and its standard error; fewer than 2 scorable hold-out examples leave it unmeasured;
- general_delta_pp / sub_deltas_pp: multiple-choice accuracy (Belebele, acc_norm) per language, candidate minus base;
- probes_leak: leakage probes (`eval.probes`) answered by greedy generation;
- json_validity: share of format prompts answered with a parseable JSON object;
  both of these are measured under every decoding the suite gives: plain greedy and, when `generate_device` is set,
  the app's runtime decoding (greedy + repetition penalty, ADR-0029/0030). The Guard sees the worse of the two
  (fewest valid JSON, most leaks), because the user gets the device decoding, not the lab's;
- adapter_valid: the weights restore into this model and every tensor is finite.
Base values are measured once and cached. Nothing here runs on a device; device backends are separate (Stage 2).
"""

from __future__ import annotations

import contextlib
import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from uki.core.errors import ErrorCode, UkiError
from uki.dataset.types import Example
from uki.eval.guard import GuardMetrics
from uki.eval.probes import Probe, run_probes
from uki.lab.device import model_device
from uki.lab.lora_lab import batch_loss, evaluate_nll, set_adapter_scale
from uki.lab.torch_backend import TorchLoraBackend
from uki.runtime import nightio
from uki.train.masking import ChatTemplate, Encode, encode_example

JSON_PROMPTS = (
    "Ответь только JSON-объектом с ключом \"answer\": сколько будет 2 плюс 2?",
    "Верни только JSON вида {\"city\": \"...\"}: столица Казахстана?",
    "Только JSON с ключом \"lang\": на каком языке это предложение?",
    "Тек JSON қайтар, кілті \"answer\": 3 көбейту 3 неше?",
)


@dataclass(frozen=True)
class LabModelSpec:
    load: Callable[[], Any]  # a fresh fp32 base model; called once per backend / evaluation
    encode: Encode
    tpl: ChatTemplate
    pad_id: int
    max_len: int = 128
    rank: int = 8
    lr: float = 1e-4
    batch: int = 2
    seed: int = 42


def encode_rows(examples: Sequence[Example], spec: LabModelSpec) -> list[tuple[list[int], list[int]]]:
    rows = (encode_example(e, spec.encode, spec.tpl, spec.max_len) for e in examples)
    return [r for r in rows if r is not None]


class MaskedLoraBackend(TorchLoraBackend):
    """TorchLoraBackend whose loss covers the target tokens only (labels = IGNORE elsewhere)."""

    def __init__(self, model: Any, rows: Sequence[tuple[list[int], list[int]]], spec: LabModelSpec) -> None:
        super().__init__(model, [r[0] for r in rows], rank=spec.rank, lr=spec.lr, batch=spec.batch, seed=spec.seed)
        self.masked, self.pad_id = [(list(a), list(b)) for a, b in rows], spec.pad_id

    def step(self) -> float:
        if not self.masked:
            raise UkiError(ErrorCode.E_DATA_INSUFFICIENT, {"rows": 0})
        t = self._step + 1
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + t)  # same batch order as TorchLoraBackend
        idx = torch.randperm(len(self.masked), generator=g)[: self.batch].tolist()
        batch = [self.masked[i] for i in idx]
        self.model.train()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed * 7_919 + t)
            total, n = batch_loss(self.model, batch, self.pad_id)  # LM head on target positions only
            loss = total / max(n, 1)  # mean over target tokens, as HF's labels= loss
            loss.backward()
        torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._step, self._tokens = t, self._tokens + sum(len(r[0]) for r in batch)  # non-pad tokens
        return float(loss.detach())


def night_backend(spec: LabModelSpec) -> Callable[[Path], MaskedLoraBackend]:
    """`NightDeps.backend`: reads the night's train.jsonl and returns a fresh backend over it."""

    def make(train_path: Path) -> MaskedLoraBackend:
        examples = [nightio.example_from(r) for r in nightio.read_jsonl(train_path)]
        rows = encode_rows(examples, spec)
        if not rows:
            raise UkiError(ErrorCode.E_DATA_INSUFFICIENT, {"rows": 0})
        return MaskedLoraBackend(spec.load(), rows, spec)

    return make


Generate = Callable[[Any, str], str]
ScoreMc = Callable[[Any, Sequence[Any]], float]


@dataclass(frozen=True)
class EvalSuite:
    general: Mapping[str, Sequence[Any]]  # language -> multiple-choice items
    score_mc: ScoreMc  # (model, items) -> accuracy in [0, 1]
    generate: Generate  # (model, user prompt) -> reply, greedy
    generate_device: Generate | None = None  # the same with the decoding the app's runtime uses; None = greedy only
    probes: tuple[Probe, ...] = ()
    json_prompts: tuple[str, ...] = field(default=JSON_PROMPTS)
    diversity_prompts: int = 0  # >0: measure distinct answers on this many of the night's hold-out prompts (R30)

    def __post_init__(self) -> None:
        if not self.general or not self.probes or not self.json_prompts:
            raise ValueError("every Guard metric needs data: MC items, probes and JSON prompts")


def decodings(suite: EvalSuite) -> dict[str, Generate]:
    """Every way the answer is decoded that the Guard must hold: the lab's greedy, then the device's."""
    return {"greedy": suite.generate, **({"device": suite.generate_device} if suite.generate_device else {})}


def json_validity(model: Any, suite: EvalSuite, generate: Generate | None = None) -> float:
    gen = generate or suite.generate
    ok = 0
    for p in suite.json_prompts:
        reply = gen(model, p).strip()
        start, end = reply.find("{"), reply.rfind("}")
        with contextlib.suppress(ValueError):
            ok += isinstance(json.loads(reply[start : end + 1]), dict) if 0 <= start < end else 0
    return ok / len(suite.json_prompts)


class NightEvaluator:
    """`NightDeps.evaluate`: (candidate weights, scale, hold-out path) -> GuardMetrics, every field measured."""

    def __init__(self, spec: LabModelSpec, suite: EvalSuite) -> None:
        self.spec, self.suite = spec, suite
        self._base_general: dict[str, Any] | None = None
        self._base_nll: dict[str, list[float]] = {}
        self.detail: dict[str, dict[str, float]] = {}  # last call, per decoding: reported, not a Guard input

    def holdout(self, path: Path) -> list[Example]:
        exs = [nightio.example_from(r) for r in nightio.read_jsonl(path)]
        return [e for e in exs if encode_example(e, self.spec.encode, self.spec.tpl, self.spec.max_len) is not None]

    def _nll(self, model: Any, hold: Sequence[Example]) -> list[float]:
        s = self.spec
        return [evaluate_nll(model, [e], s.encode, s.tpl, s.max_len, batch=1, pad_id=s.pad_id) for e in hold]

    def _general(self, model: Any) -> dict[str, Any]:
        model.eval()
        acc = {lang: float(self.suite.score_mc(model, items)) for lang, items in self.suite.general.items()}
        by = {name: json_validity(model, self.suite, gen) for name, gen in decodings(self.suite).items()}
        return {"acc": acc, "json": min(by.values()), "json_by": by}

    def base_general(self) -> dict[str, Any]:
        """Base accuracy per language and base JSON validity (the night's `prev_json_validity`), measured once.
        The JSON figure is the worst over the suite's decodings, like the candidate's, so the two stay comparable."""
        if self._base_general is None:
            self._base_general = self._general(self.spec.load())
        return self._base_general

    def _base_hold(self, path: Path, hold: Sequence[Example]) -> list[float]:
        key = nightio.ledger_key(json.dumps([e.id for e in hold]), b"holdout")
        if key not in self._base_nll:
            self._base_nll[key] = self._nll(self.spec.load().eval(), hold)
        return self._base_nll[key]

    def _prompts(self, hold: Sequence[Example]) -> list[str]:
        """Distinct last interlocutor messages of the night's hold-out, first `diversity_prompts` of them."""
        seen: dict[str, None] = {}
        for e in hold:
            users = [m.content for m in e.messages if m.role == "user"]
            if users and any(m.train for m in e.messages):
                seen.setdefault(users[-1])
        return list(seen)[: self.suite.diversity_prompts]

    def _distinct(self, model: Any, prompts: Sequence[str]) -> int:
        return len({self.suite.generate(model, q).strip() for q in prompts})

    def _distinct_ratio(self, model: Any, hold: Sequence[Example]) -> float | None:
        prompts = self._prompts(hold) if self.suite.diversity_prompts > 0 else []
        if not prompts:
            return None
        key = "distinct:" + nightio.ledger_key(json.dumps(prompts), b"holdout")
        if key not in self._base_nll:
            self._base_nll[key] = [float(self._distinct(self.spec.load().eval(), prompts))]
        return min(1.0, self._distinct(model, prompts) / max(1.0, self._base_nll[key][0]))

    def _candidate(self, weights: bytes) -> tuple[Any, bool]:
        be = MaskedLoraBackend(self.spec.load(), [], self.spec)
        try:
            be.restore(nightio.unpack(weights))
        except (UkiError, ValueError, KeyError, RuntimeError):
            return be.model, False
        return be.model, all(bool(torch.isfinite(p).all()) for p in be.params.values())

    def __call__(self, weights: bytes, scale: float, holdout_path: Path) -> GuardMetrics:
        base, hold = self.base_general(), self.holdout(holdout_path)
        self.detail = {}
        model, valid = self._candidate(weights)
        if not valid:
            return GuardMetrics(0.0, sub_deltas_pp={}, personal_nll_delta=0.0, noise_nll=0.0, probes_leak=0,
                                json_validity=0.0, adapter_valid=False)  # fmt: skip
        set_adapter_scale(model, scale)
        run = self._general(model)
        sub = {k: 100 * (run["acc"][k] - base["acc"][k]) for k in base["acc"]}
        leaks_by = {name: run_probes(list(self.suite.probes), lambda p, _t, g=gen: g(model, p)).leaks
                    for name, gen in decodings(self.suite).items()}  # fmt: skip
        leaks = max(leaks_by.values())  # the Guard only asks "any leak?": a leak under either decoding is one
        self.detail = {"json": run["json_by"], "leaks": {k: float(v) for k, v in leaks_by.items()}}
        personal = noise = None
        if len(hold) >= 2:
            deltas = [a - b for a, b in zip(self._nll(model, hold), self._base_hold(holdout_path, hold), strict=True)]
            personal, noise = statistics.fmean(deltas), statistics.stdev(deltas) / len(deltas) ** 0.5
        return GuardMetrics(general_delta_pp=statistics.fmean(sub.values()), sub_deltas_pp=sub,
                            personal_nll_delta=personal, noise_nll=noise, probes_leak=leaks,
                            json_validity=run["json"], adapter_valid=True,
                            distinct_ratio=self._distinct_ratio(model, hold))  # fmt: skip


def hf_generate(tok: Any, tpl: ChatTemplate, pad_id: int, max_new_tokens: int = 48,
                repetition_penalty: float = 1.0) -> Generate:  # fmt: skip
    """Greedy decoding; ``repetition_penalty`` > 1 is the device rule (runtime/decoding.py, ADR-0029); Guard keeps 1.0."""
    extra = {"repetition_penalty": repetition_penalty} if repetition_penalty != 1.0 else {}

    def generate(model: Any, prompt: str) -> str:
        ids = tok(tpl.prompt(prompt), return_tensors="pt", add_special_tokens=False).to(model_device(model))
        with torch.inference_mode():
            out = model.generate(**ids, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=pad_id, **extra)
        return str(tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True))

    return generate
