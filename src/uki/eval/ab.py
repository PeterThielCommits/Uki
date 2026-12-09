"""Blind A/B for Gate 1 (7.7): sessions, controls, attention checks, analysis by PREREG.

The blinding log (which side is Tuned) is stored apart from the respondent's view.
`decide_gate1` is the fixed TZ criterion; it is NOT configurable.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from uki.eval.stats import cluster_bootstrap_ci, wilson

GATE1_THRESHOLD = 0.70  # fixed by the TZ; changing it requires a human decision, not a config flag
GATE1_MIN_RESPONDENTS = 10  # fixed by the PREREG / ADR-0006 ("≥ 10 респондентах после исключений"); a floor, not a flag


UNDERPOWERED_BAND = (0.65, 0.75)  # PREREG: a point estimate inside is flagged underpowered


def decide_gate1(point_estimate: float) -> Literal["PASS", "FAIL"]:
    return "PASS" if point_estimate >= GATE1_THRESHOLD else "FAIL"


@dataclass(frozen=True)
class ABConfig:
    seed: int = 42
    n_pairs: int = 20
    n_controls: int = 2
    n_attention: int = 1
    bootstrap: int = 20_000
    min_respondents: int = GATE1_MIN_RESPONDENTS  # may only be raised: below the PREREG floor PASS would be meaningless

    def __post_init__(self) -> None:
        if self.min_respondents < GATE1_MIN_RESPONDENTS:
            raise ValueError(f"min_respondents must be >= {GATE1_MIN_RESPONDENTS} (Gate 1 PREREG)")
        real = self.n_pairs - self.n_controls - self.n_attention
        if self.n_controls < 0 or self.n_attention < 0 or real < max(1, self.n_controls):
            raise ValueError("n_pairs must leave at least max(1, n_controls) real pairs after controls and attention")


@dataclass(frozen=True)
class Pair:
    pair_id: str
    prompt_id: str
    kind: str
    lang: str
    left: str
    right: str
    left_is_tuned: bool | None  # None for attention checks
    control_of: str | None = None
    attention: bool = False
    expected_side: str | None = None  # attention only


@dataclass(frozen=True)
class Session:
    respondent: str
    pairs: tuple[Pair, ...]

    def respondent_view(self) -> list[dict[str, str]]:
        return [{"pair_id": p.pair_id, "prompt_id": p.prompt_id, "left": p.left, "right": p.right} for p in self.pairs]

    def blinding_log(self) -> dict[str, bool]:
        return {p.pair_id: bool(p.left_is_tuned) for p in self.pairs if p.left_is_tuned is not None}


def _rng(*parts: object) -> random.Random:
    return random.Random(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest())  # noqa: S311 - blinding RNG, not crypto


def build_session(respondent: str, items: Sequence[Mapping[str, Any]], cfg: ABConfig) -> Session:
    rng = _rng(cfg.seed, respondent)
    n_real = cfg.n_pairs - cfg.n_controls - cfg.n_attention
    if len(items) < n_real:
        raise ValueError(f"need at least {n_real} items for a session, got {len(items)}")
    chosen = rng.sample(list(items), n_real)
    sides = [i % 2 == 0 for i in range(n_real)]  # balanced, then shuffled
    rng.shuffle(sides)
    pairs: list[Pair] = []
    for i, (it, left_tuned) in enumerate(zip(chosen, sides, strict=True)):
        a, b = (it["tuned"], it["base"]) if left_tuned else (it["base"], it["tuned"])
        pairs.append(Pair(f"{respondent}-{i:02d}", it["prompt_id"], it["kind"], it["lang"], a, b, left_tuned))
    for j, orig in enumerate(rng.sample(pairs[:n_real], cfg.n_controls)):
        pairs.append(Pair(f"{respondent}-c{j}", orig.prompt_id, orig.kind, orig.lang, orig.right, orig.left,
                          not orig.left_is_tuned, control_of=orig.pair_id))  # fmt: skip
    for k in range(cfg.n_attention):
        side = rng.choice(("left", "right"))
        good, bad = "Ответ по теме вопроса.", "asdf qwer zxcv 1234 !!!"
        left, right = (good, bad) if side == "left" else (bad, good)
        pairs.append(Pair(f"{respondent}-a{k}", f"attn{k}", "attention", "ru", left, right, None, attention=True,
                          expected_side=side))  # fmt: skip
    rng.shuffle(pairs)
    return Session(respondent, tuple(pairs))


@dataclass(frozen=True)
class PairScheduler:
    """On-device version A/B: deterministic side randomization between adapter versions."""

    seed: int

    def next_pair(self, version_a: str, version_b: str, prompt_id: str, text_a: str, text_b: str) -> Pair:
        a_left = _rng(self.seed, version_a, version_b, prompt_id).random() < 0.5
        left, right = (text_a, text_b) if a_left else (text_b, text_a)
        return Pair(f"{version_a}-{version_b}-{prompt_id}", prompt_id, "version", "ru", left, right, a_left)


@dataclass(frozen=True)
class Analysis:
    point: float
    wilson_ci: tuple[float, float]
    cluster_ci: tuple[float, float]
    n_respondents: int
    n_pairs: int
    excluded: tuple[str, ...]
    control_consistency: float
    by_kind: dict[str, float]
    by_lang: dict[str, float]
    per_respondent: dict[str, float]
    decision: Literal["PASS", "FAIL"]
    underpowered: bool


def _chose_tuned(p: Pair, side: str) -> bool:
    return (side == "left") == bool(p.left_is_tuned)


def _agg(d: Mapping[str, Sequence[int]]) -> dict[str, float]:
    return {key: round(sum(v) / len(v), 4) for key, v in sorted(d.items())}


def analyze(sessions: Mapping[str, Session], responses: Mapping[str, Mapping[str, str]], cfg: ABConfig) -> Analysis:
    excluded: list[str] = []
    wins: dict[str, list[int]] = {}
    kind_hits: dict[str, list[int]] = defaultdict(list)
    lang_hits: dict[str, list[int]] = defaultdict(list)
    ctrl_ok = ctrl_n = 0
    for r, sess in sessions.items():
        resp = responses.get(r, {})
        att_ok = all(resp.get(p.pair_id) == p.expected_side for p in sess.pairs if p.attention)
        complete = all(resp.get(p.pair_id) in ("left", "right") for p in sess.pairs)  # typos must not become "right"
        if not att_ok or not complete:
            excluded.append(r)
            continue
        by_id = {p.pair_id: p for p in sess.pairs}
        for p in sess.pairs:
            if p.control_of:
                ctrl_n += 1
                ctrl_ok += _chose_tuned(p, resp[p.pair_id]) == _chose_tuned(by_id[p.control_of], resp[p.control_of])
        real = [p for p in sess.pairs if not p.attention and not p.control_of]
        flags = [int(_chose_tuned(p, resp[p.pair_id])) for p in real]
        wins[r] = flags
        for p, f in zip(real, flags, strict=True):
            kind_hits[p.kind].append(f)
            lang_hits[p.lang].append(f)
    total = sum(len(v) for v in wins.values())
    k = sum(sum(v) for v in wins.values())
    if total == 0:
        return Analysis(0.0, (0.0, 0.0), (0.0, 0.0), 0, 0, tuple(sorted(excluded)), 0.0, {}, {}, {}, "FAIL", True)
    point = k / total
    cl = cluster_bootstrap_ci(wins, B=cfg.bootstrap, seed=cfg.seed)
    enough = len(wins) >= cfg.min_respondents
    return Analysis(
        point=point, wilson_ci=wilson(k, total), cluster_ci=cl, n_respondents=len(wins), n_pairs=total,
        excluded=tuple(sorted(excluded)), control_consistency=ctrl_ok / max(ctrl_n, 1), by_kind=_agg(kind_hits),
        by_lang=_agg(lang_hits), per_respondent={r: round(sum(v) / len(v), 4) for r, v in wins.items()},
        decision=decide_gate1(point) if enough else "FAIL", underpowered=not enough or UNDERPOWERED_BAND[0] <= point <= UNDERPOWERED_BAND[1],
    )  # fmt: skip
