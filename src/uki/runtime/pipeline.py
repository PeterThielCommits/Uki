"""End-to-end night (8.8): the ten NightRunner phases wired to the real modules.

PRECHECK (PowerPolicy) → INGEST_DELTA (ingest, only records not seen in earlier nights) → SCRUB (PII, record level)
→ DATASET_DELTA (dataset build + PII gate) → PLAN (PlanSolver) → TRAIN (chunk runner + checkpoints, any backend)
→ GUARD (decide) → DECIDE (signed adapter store) → REPORT (morning summary) → CLEANUP (work files deleted, ledger).

Phases hand data over through files in `<root>/work`, so a night killed in any phase resumes at that phase. Every
phase is idempotent on re-run. The backend, the Guard evaluator, the planner, the power probe and the inbox are
injected: the lab runs this with the numpy reference backend; device ports plug in their own.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import shutil
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from uki.core.errors import ErrorCode, UkiError
from uki.core.fsutil import atomic_write
from uki.core.runid import config_hash
from uki.dataset.build import BuildConfig, build_dataset
from uki.dataset.manifest import manifest_hash
from uki.dataset.types import Example
from uki.devices.ladder import QWEN3_LADDER, ModelStep
from uki.devices.plan import NightPlan, NightWindow, solve
from uki.devices.profile import DeviceProfile
from uki.eval.guard import Decision, GuardMetrics, GuardThresholds, decide
from uki.ingest.base import ImportContext
from uki.ingest.dispatch import import_bytes
from uki.pii.scrub import ScrubContext, scrub
from uki.runtime import nightio as io
from uki.runtime.adapters import AdapterStore, BaseSpec, LoraSpec, make_header
from uki.runtime.checkpoint import CheckpointStore
from uki.runtime.chunk import ChunkLimits, TrainBackend, run_chunk
from uki.runtime.night import PHASES, NightBudget, NightContext, NightRunner, Phase, PhaseOutcome
from uki.runtime.power import PowerPolicy, PowerSnapshot

_NIGHT_ID = re.compile(r"[A-Za-z0-9-]{1,32}")  # fullmatch; same as schemas/night_report.v1.json


@dataclass(frozen=True)
class NightConfig:
    root: Path
    owner_id: str | None
    salt: bytes = field(repr=False)  # device-local secret (Keychain/Keystore): PII surrogates and the ledger
    adapter_key: bytes = field(repr=False)  # HMAC key of the adapter store
    base: BaseSpec
    lora: LoraSpec
    other_names: tuple[str, ...] = ()
    owner_names: tuple[str, ...] = ()  # how WhatsApp exports name the owner (display name, phone); never guessed
    seed: int = 42
    min_tokens: int = 10_000
    train_steps: int = 40
    checkpoint_every_s: float = 30.0
    budget: NightBudget = NightBudget()
    thresholds: GuardThresholds = GuardThresholds()
    prev_json_validity: float = 1.0
    replay_path: Path | None = None  # general examples shipped with the app (jsonl of training_example rows)
    replay_share: float = 0.0  # share of replay in the night's train set; 0 = off (ADR-0023)
    max_target_chars: int | None = 1200  # long messages -> continuation pieces that fit the training sequence

    def __post_init__(self) -> None:
        if len(self.salt) < 16 or len(self.adapter_key) < 32:
            raise ValueError("salt must be >= 16 bytes and adapter_key >= 32 bytes")
        if self.train_steps < 1 or self.min_tokens < 0:
            raise ValueError("train_steps >= 1 and min_tokens >= 0")
        if not (math.isfinite(self.checkpoint_every_s) and self.checkpoint_every_s > 0):
            raise ValueError("checkpoint_every_s must be finite and positive")
        if not math.isfinite(self.prev_json_validity):
            raise ValueError("prev_json_validity must be finite")
        if not (math.isfinite(self.replay_share) and 0 <= self.replay_share < 0.9):
            raise ValueError("replay_share must be in [0, 0.9)")
        if self.max_target_chars is not None and self.max_target_chars < 64:
            raise ValueError("max_target_chars must be >= 64 or None")
        if self.replay_share > 0 and self.replay_path is None:
            raise ValueError("replay_share > 0 needs a replay_path")


@dataclass(frozen=True)
class NightDeps:
    inbox: Callable[[], Sequence[tuple[str, bytes]]]  # (file name, bytes) exported by the user since last night
    power: Callable[[], PowerSnapshot]
    planner: Callable[[int], NightPlan]  # train target tokens -> plan
    backend: Callable[[Path], TrainBackend]  # path of train.jsonl -> fresh backend
    backend_name: str
    evaluate: Callable[[bytes, float, Path], GuardMetrics]  # (candidate weights, scale, night's holdout.jsonl)
    clock: Callable[[], float]
    policy: PowerPolicy = PowerPolicy()
    on_phase: Callable[[str], None] = lambda _name: None  # test / telemetry hook, called before every phase


def device_planner(profile: DeviceProfile, ladder: Sequence[ModelStep] = QWEN3_LADDER,
                   window: NightWindow | None = None, duty: float = 0.5,
                   companion_available: bool = False) -> Callable[[int], NightPlan]:  # fmt: skip
    """PlanSolver for one device. duty 0.5 is a [PROPOSAL] planning share until the governor's duty is measured (Q1)."""
    win = window or NightWindow()
    return lambda tokens: solve(profile, ladder, win, duty, tokens, companion_available)


class _Night:
    def __init__(self, cfg: NightConfig, deps: NightDeps, night_id: str) -> None:
        self.cfg, self.deps, self.night_id = cfg, deps, night_id
        self.work, self.ckpt = cfg.root / "work", cfg.root / "ckpt"

    # --- helpers ---------------------------------------------------------------------------------------------------
    def _stop(self) -> ErrorCode | None:
        return self.deps.policy.check(self.deps.power())

    def _plan(self) -> NightPlan:
        raw = io.read_json(self.work / "plan.json")
        try:
            return NightPlan(**{**raw, "rejected": tuple(raw["rejected"])})
        except (KeyError, TypeError):
            raise UkiError(ErrorCode.E_DATASET_INVALID) from None

    def _hashes(self) -> dict[str, str]:
        manifest = io.read_json(self.work / "manifest.json")
        cfg = {"steps": self.cfg.train_steps, "seed": self.cfg.seed, "backend": self.deps.backend_name,
               "lora": asdict(self.cfg.lora), "replay_share": self.cfg.replay_share}  # fmt: skip
        data = str(manifest["train_sha256"]) + (f"+replay:{manifest['replay_sha256']}" if manifest.get("replay_sha256") else "")
        return {"base": f"{self.cfg.base.model_id}@{self.cfg.base.revision_sha}", "tokenizer": self.cfg.base.tokenizer_hash,
                "dataset_manifest": data, "config": config_hash(cfg)}  # fmt: skip

    def _replay(self, n_train: int) -> list[Example]:
        """Replay examples for tonight: share/(1-share) of the personal train set, sampled per night (seed, night id),
        so successive nights cover the pack while a resumed night draws the same sample."""
        if self.cfg.replay_share == 0 or self.cfg.replay_path is None:
            return []
        try:
            pack = [replace(io.example_from(r), kind="replay") for r in io.read_jsonl(self.cfg.replay_path)]
        except OSError:
            raise UkiError(ErrorCode.E_DATASET_INVALID) from None
        if not pack:
            raise UkiError(ErrorCode.E_DATASET_INVALID, {"replay": 0})
        k = min(len(pack), round(self.cfg.replay_share * n_train / (1 - self.cfg.replay_share)))
        pick = random.Random(f"{self.cfg.seed}/replay/{self.night_id}").sample(range(len(pack)), k)  # noqa: S311
        return [pack[i] for i in sorted(pick)]

    def _store(self) -> AdapterStore:
        return AdapterStore(self.cfg.root / "adapters", self.cfg.adapter_key, self.cfg.base, self.cfg.lora)

    # --- phases ----------------------------------------------------------------------------------------------------
    def precheck(self, _ctx: NightContext) -> PhaseOutcome:
        snap = self.deps.power()
        code = self.deps.policy.check(snap)
        if code is not None:
            raise UkiError(code)
        return PhaseOutcome(True, {"battery_pct": snap.battery_pct})

    def ingest_delta(self, _ctx: NightContext) -> PhaseOutcome:
        seen = io.read_ledger(self.cfg.root / "ledger.json")
        new: dict[str, Any] = {}
        issues = 0
        for name, data in self.deps.inbox():
            res = import_bytes(name, data, ImportContext(self.cfg.owner_id, f"inbox/{name}", self.cfg.owner_names))
            issues += len(res.issues)
            for r in res.records:
                if io.ledger_key(r.id, self.cfg.salt) not in seen:
                    new.setdefault(r.id, r)
        if not new:
            raise UkiError(ErrorCode.E_DATA_INSUFFICIENT, {"records": 0})
        io.write_jsonl(self.work / "records.jsonl", (r.to_dict() for r in new.values()))
        io.write_json(self.work / "ingested.json", sorted(io.ledger_key(i, self.cfg.salt) for i in new))
        return PhaseOutcome(True, {"records_new": len(new), "import_issues": issues})

    def scrub_phase(self, _ctx: NightContext) -> PhaseOutcome:
        raw_path, out_path = self.work / "records.jsonl", self.work / "scrubbed.jsonl"
        if not raw_path.exists() and out_path.exists():
            return PhaseOutcome(True)  # already scrubbed in an earlier window; raw text is gone
        kept, totals, dropped = [], Counter[str](), 0
        for r in io.records_from(io.read_jsonl(raw_path)):
            role = r.author.role if r.author.role in ("user", "other") else "unknown"
            res = scrub(r.text, ScrubContext(role, known_other_names=self.cfg.other_names, salt=self.cfg.salt))
            totals.update(res.counts)
            if res.dropped:
                dropped += 1
                continue
            kept.append(r if res.text == r.text else replace(r, text=res.text, structure=()))
        io.write_jsonl(out_path, (r.to_dict() for r in kept))
        raw_path.unlink()
        counts = {f"pii_{k}": v for k, v in totals.items() if re.fullmatch(r"[a-z0-9_]{1,44}", k)}
        return PhaseOutcome(True, {**counts, "records_dropped_secrets": dropped})

    def dataset_delta(self, _ctx: NightContext) -> PhaseOutcome:
        records = io.records_from(io.read_jsonl(self.work / "scrubbed.jsonl"))
        cfg = BuildConfig(seed=self.cfg.seed, min_tokens=self.cfg.min_tokens, other_names=self.cfg.other_names,
                          salt=self.cfg.salt, max_target_chars=self.cfg.max_target_chars)  # fmt: skip
        res = build_dataset(records, cfg)
        replay = self._replay(len(res.train))
        io.pii_gate(m.content for e in (*res.train, *replay, *res.holdout) for m in e.messages)  # the pack too
        io.write_jsonl(self.work / "train.jsonl", (io.example_row(e) for e in (*res.train, *replay)))
        io.write_jsonl(self.work / "holdout.jsonl", (io.example_row(e) for e in res.holdout))
        manifest = {**res.manifest, "replay_examples": len(replay),
                    "replay_sha256": manifest_hash(replay) if replay else None}  # fmt: skip
        io.write_json(self.work / "manifest.json", manifest)
        return PhaseOutcome(True, {"train_examples": len(res.train), "holdout_examples": len(res.holdout),
                                   "replay_examples": len(replay),
                                   "train_target_tokens": res.manifest["train_target_tokens"]})  # fmt: skip

    def plan(self, _ctx: NightContext) -> PhaseOutcome:
        tokens = int(io.read_json(self.work / "manifest.json")["train_target_tokens"])
        plan = self.deps.planner(tokens)
        io.write_json(self.work / "plan.json", asdict(plan))
        return PhaseOutcome(True, {"plan_tokens_per_night": plan.tokens_per_night}, mode=plan.mode)

    def train(self, ctx: NightContext) -> PhaseOutcome:
        if self._plan().mode != "train_local":
            return PhaseOutcome(True)
        hashes, store = self._hashes(), CheckpointStore(self.ckpt)
        be = self.deps.backend(self.work / "train.jsonl")
        latest = store.load_latest(hashes)
        if latest is not None:
            be.restore(latest[1])
        remaining = self.cfg.train_steps - be.global_step
        if remaining <= 0:
            return PhaseOutcome(True)
        seconds = ctx.train_deadline_s - self.deps.clock()
        if seconds <= 0:
            raise UkiError(ErrorCode.E_WINDOW_EXHAUSTED)
        limits = ChunkLimits(remaining, seconds, self.cfg.checkpoint_every_s)
        res = run_chunk(be, store, hashes, limits, self.deps.clock, self._stop)
        if res.stopped_by is not None:
            raise UkiError(res.stopped_by)
        return PhaseOutcome(be.global_step >= self.cfg.train_steps)

    def guard(self, _ctx: NightContext) -> PhaseOutcome:
        if self._plan().mode != "train_local":
            io.write_json(self.work / "decision.json", {"decision": "skipped"})
            return PhaseOutcome(True, {"trained_steps": 0, "guard_rolled_back": 0})
        latest = CheckpointStore(self.ckpt).load_latest(self._hashes())
        if latest is None:
            raise UkiError(ErrorCode.E_CHECKPOINT_CORRUPT)
        state, files = latest
        weights = io.pack(files)
        hold = self.work / "holdout.jsonl"
        d = decide(lambda s: self.deps.evaluate(weights, s, hold), self.cfg.prev_json_validity, self.cfg.thresholds)
        atomic_write(self.work / "candidate.bin", weights)
        io.write_json(self.work / "decision.json", {"decision": d.decision, "scale": d.scale,
                                                    "reason": d.reason.value if d.reason else None,
                                                    "tokens_seen": state.tokens_seen,
                                                    "candidate_sha256": hashlib.sha256(weights).hexdigest()})  # fmt: skip
        return PhaseOutcome(True, {"trained_steps": state.global_step,
                                   "guard_rolled_back": int(d.decision == "rolled_back")})  # fmt: skip

    def decide_phase(self, _ctx: NightContext) -> PhaseOutcome:
        raw = io.read_json(self.work / "decision.json")
        if raw["decision"] in ("skipped", "rolled_back"):
            return PhaseOutcome(True, {"adapter_promoted": 0})
        store, aid = self._store(), f"ad-{self.night_id}"
        if not (store.root / aid).exists():
            header = make_header(aid, self.cfg.base, rank=self.cfg.lora.rank, alpha=self.cfg.lora.alpha,
                                 targets=self.cfg.lora.targets, night_index=len(store.accepted_history()),
                                 parent=store.current(), dataset_hash=self._hashes()["dataset_manifest"],
                                 config_hash=self._hashes()["config"], tokens_seen=int(raw["tokens_seen"]),
                                 seed=self.cfg.seed, backend=self.deps.backend_name)  # fmt: skip
            store.put(header, (self.work / "candidate.bin").read_bytes())
        store.apply(Decision(raw["decision"], raw["scale"]), aid)
        return PhaseOutcome(True, {"adapter_promoted": 1})

    def report(self, ctx: NightContext) -> PhaseOutcome:
        raw = io.read_json(self.work / "decision.json")
        morning = {"night_id": self.night_id, "mode": self._plan().mode, "decision": raw["decision"],
                   "scale": raw.get("scale"), "reason": raw.get("reason"), "counts": dict(ctx.counts),
                   "candidate_sha256": raw.get("candidate_sha256"),
                   "adapter_in_service": self._store().current()}  # fmt: skip
        io.write_json(self.cfg.root / "morning.json", morning)
        return PhaseOutcome(True)

    def cleanup(self, _ctx: NightContext) -> PhaseOutcome:
        ingested = self.work / "ingested.json"
        if ingested.exists():
            keys = io.read_json(ingested)
            ledger = io.read_ledger(self.cfg.root / "ledger.json") | frozenset(keys)
            io.write_json(self.cfg.root / "ledger.json", sorted(ledger))
        for d in (self.work, self.ckpt):
            shutil.rmtree(d, ignore_errors=True)
        return PhaseOutcome(True)

    def phases(self) -> Mapping[str, Phase]:
        impl: dict[str, Phase] = {
            "PRECHECK": self.precheck, "INGEST_DELTA": self.ingest_delta, "SCRUB": self.scrub_phase,
            "DATASET_DELTA": self.dataset_delta, "PLAN": self.plan, "TRAIN": self.train, "GUARD": self.guard,
            "DECIDE": self.decide_phase, "REPORT": self.report, "CLEANUP": self.cleanup,
        }  # fmt: skip
        return {name: self._hooked(name, impl[name]) for name in PHASES}

    def _hooked(self, name: str, fn: Phase) -> Phase:
        def run(ctx: NightContext) -> PhaseOutcome:
            self.deps.on_phase(name)
            return fn(ctx)

        return run


def run_night(cfg: NightConfig, deps: NightDeps, night_id: str) -> dict[str, Any]:
    """Run (or resume) one night; returns the NightReport (numbers and closed codes only)."""
    if not _NIGHT_ID.fullmatch(night_id):
        raise ValueError("night_id must match [A-Za-z0-9-]{1,32}")
    cfg.root.mkdir(parents=True, exist_ok=True)
    night = _Night(cfg, deps, night_id)
    runner = NightRunner(cfg.root / "night_state.json", night.phases(), cfg.budget, deps.clock)
    return runner.run(night_id)
