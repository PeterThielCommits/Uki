"""Build the nightly TrainSet/HoldOut with an auditable filter funnel (section 6.4)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from uki.core.errors import ErrorCode, UkiError
from uki.core.types import Record
from uki.dataset.dedup import near_duplicates
from uki.dataset.knowledge import extract_knowledge
from uki.dataset.manifest import manifest_hash
from uki.dataset.split import split_by_conversation
from uki.dataset.style import style_examples
from uki.dataset.types import Example, Msg
from uki.pii.report import PIIReport
from uki.pii.scrub import ScrubContext, ScrubResult, scrub

GENERATOR_VERSION = "dataset-v1"
_MIN_CHARS, _MAX_CHARS = 2, 4000


@dataclass(frozen=True)
class BuildConfig:
    seed: int = 42
    min_tokens: int = 10_000  # cold-start gate [HYPOTHESIS]; real N_min comes from dose-response (7.6)
    window: int = 6
    max_gap_s: float = 6 * 3600
    holdout_frac: float = 0.1
    min_holdout: int = 5
    other_names: tuple[str, ...] = ()
    names_policy: str = "surrogate"
    near_dup_threshold: float = 0.85
    min_grounded: float = 0.8
    max_target_chars: int | None = 1200  # long messages -> continuation pieces (style.py); None = keep whole
    salt: bytes | None = None  # None => derived from seed: lab/tests only; devices pass a Keychain-held salt


@dataclass(frozen=True)
class BuildResult:
    train: tuple[Example, ...]
    holdout: tuple[Example, ...]
    manifest: dict[str, Any] = field(default_factory=dict)
    pii: PIIReport = field(default_factory=PIIReport)


def _require_train(train: list[Example], hold: list[Example]) -> None:
    """An empty train split is a data/split defect, never a silent 'trained on nothing' night."""
    if not train or not hold:
        raise UkiError(ErrorCode.E_DATA_INSUFFICIENT, {"train": len(train), "holdout": len(hold)})


def approx_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))  # crude proxy; model tokenizer replaces it at training time


def _scrub_example(
    e: Example, ctx_user: ScrubContext, ctx_other: ScrubContext
) -> tuple[Example | None, list[ScrubResult]]:
    new, results = [], []
    for m in e.messages:
        ctx = ctx_user if m.role == "assistant" else ctx_other  # the owner's own turns, trained or context
        r = scrub(m.content, ctx)
        results.append(r)
        new.append(Msg(m.role, r.text, m.train))
    if any(r.dropped for r in results):
        return None, results
    return Example(e.kind, e.lang, tuple(new), e.source_ref, e.quality, e.conversation), results


def _fit(e: Example) -> Example:
    """Drop the oldest context turns until the example fits `_MAX_CHARS`: a long earlier message must not cost the
    reply that follows it. The trained turn and everything after the first trained turn are never touched."""
    msgs = list(e.messages)
    while len(msgs) > 1 and not msgs[0].train and sum(len(m.content) for m in msgs) > _MAX_CHARS:
        msgs.pop(0)
    return e if len(msgs) == len(e.messages) else Example(e.kind, e.lang, tuple(msgs), e.source_ref, e.quality,
                                                            e.conversation)  # fmt: skip


def _scrubbed_candidates(
    cands: list[Example], cfg: BuildConfig, funnel: Counter[str]
) -> tuple[list[Example], list[ScrubResult]]:
    salt = cfg.salt if cfg.salt is not None else hashlib.sha256(f"lab-salt:{cfg.seed}".encode()).digest()
    ctx_user = ScrubContext("user", known_other_names=cfg.other_names, names_policy=cfg.names_policy, salt=salt)  # type: ignore[arg-type]
    ctx_other = ScrubContext("other", known_other_names=cfg.other_names, names_policy=cfg.names_policy, salt=salt)  # type: ignore[arg-type]
    kept: list[Example] = []
    all_results: list[ScrubResult] = []
    for e in map(_fit, cands):
        total_len = sum(len(m.content) for m in e.messages)
        target_len = sum(len(m.content) for m in e.messages if m.train)
        if target_len < _MIN_CHARS or total_len > _MAX_CHARS:
            funnel["drop_length"] += 1
            continue
        if e.kind == "knowledge" and e.quality.get("grounded", 0) < cfg.min_grounded:
            funnel["drop_ungrounded"] += 1
            continue
        scrubbed, results = _scrub_example(e, ctx_user, ctx_other)
        all_results.extend(results)
        if scrubbed is None:
            funnel["drop_dense_secrets"] += 1
            continue
        kept.append(scrubbed)
    funnel["after_pii_scrub"] = len(kept)
    return kept, all_results


def _answer_key(e: Example) -> str:
    return re.sub(r"\W+", " ", e.messages[-1].content.lower()).strip()


def _dedup(kept: list[Example], cfg: BuildConfig, funnel: Counter[str]) -> list[Example]:
    seen: set[str] = set()
    answers: set[str] = set()
    uniq: list[Example] = []
    for e in kept:
        if e.id in seen:
            funnel["drop_exact_dup"] += 1
            continue
        if e.kind == "knowledge" and _answer_key(e) in answers:
            funnel["drop_knowledge_dup"] += 1  # same fact from another document: would leak across the split
            continue
        seen.add(e.id)
        answers.update([_answer_key(e)] if e.kind == "knowledge" else [])
        uniq.append(e)
    dup = near_duplicates(
        [next(m.content for m in reversed(e.messages) if m.train) for e in uniq], cfg.near_dup_threshold
    )
    # near-dup removal applies to the style stream only: definition Q/A legitimately share boilerplate
    drop_idx = {i for i in dup if uniq[i].kind == "style"}
    funnel["drop_near_dup"] = len(drop_idx)
    return [e for i, e in enumerate(uniq) if i not in drop_idx]


def _output_gate(uniq: list[Example]) -> None:
    """Re-scan the finished dataset; any residual secret aborts the build."""
    from uki.pii.detect import SECRET_TYPES, detect_spans

    for e in uniq:
        for m in e.messages:
            if any(s.type in SECRET_TYPES for s in detect_spans(m.content)):
                raise UkiError(ErrorCode.E_PII_GATE_FAILED, {"examples": len(uniq)})


def build_dataset(records: list[Record], cfg: BuildConfig) -> BuildResult:
    funnel: Counter[str] = Counter(input_records=len(records))
    cands = [*style_examples(records, cfg.window, cfg.max_gap_s, cfg.max_target_chars), *extract_knowledge(records)]
    funnel["candidates"] = len(cands)
    funnel["candidates_style"] = sum(e.kind == "style" for e in cands)
    funnel["candidates_knowledge"] = sum(e.kind == "knowledge" for e in cands)
    kept, all_results = _scrubbed_candidates(cands, cfg, funnel)
    uniq = _dedup(kept, cfg, funnel)
    _output_gate(uniq)
    funnel["after_filters"] = len(uniq)
    tokens = sum(approx_tokens(m.content) for e in uniq for m in e.messages if m.train)
    if tokens < cfg.min_tokens:
        raise UkiError(ErrorCode.E_DATA_INSUFFICIENT, {"tokens": tokens, "min_tokens": cfg.min_tokens})
    train, hold = split_by_conversation(uniq, cfg.seed, cfg.holdout_frac, cfg.min_holdout)
    _require_train(train, hold)
    funnel["train"], funnel["holdout"] = len(train), len(hold)
    funnel["drop_holdout_overlap"] = len(uniq) - len(train) - len(hold)
    by_lang = Counter(e.lang for e in train)
    by_kind = Counter(e.kind for e in train)
    manifest = {
        "schema_version": 1, "generator_version": GENERATOR_VERSION, "seed": cfg.seed,
        "train_sha256": manifest_hash(train), "holdout_sha256": manifest_hash(hold), "funnel": dict(funnel),
        "train_target_tokens": sum(approx_tokens(m.content) for e in train for m in e.messages if m.train),
        "train_by_lang": dict(by_lang), "train_by_kind": dict(by_kind), "teacher": None,
        "filters": {"near_dup_threshold": cfg.near_dup_threshold, "min_grounded": cfg.min_grounded},
    }  # fmt: skip
    return BuildResult(tuple(train), tuple(hold), manifest, PIIReport.from_results(all_results))
