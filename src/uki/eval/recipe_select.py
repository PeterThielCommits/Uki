"""LoRA recipe selection by the rule fixed BEFORE the K1 sweep (docs/ml/REPORTS/K1-PREREG.md, "Правило выбора").

Pure functions over the sweep's JSONL rows; no torch. A row is one (recipe, persona, seed) run with
`style_delta` (per hold-out example, tuned - base NLL), `general_delta_rel_pct`, `trainable_params` and an optional
`curve_delta_tok_nll` ({"5": ..., "40": ...}). A recipe is (group, rank, lr).
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

GENERAL_LIMIT_PCT = 2.5  # PREREG-replay criterion, on EVERY persona
MARGIN_FRAC = 0.05  # of |best style delta|
BOOT = 4000

Recipe = tuple[str, int, float]


@dataclass(frozen=True)
class RecipeStats:
    recipe: Recipe
    style: float  # mean over personas of the per-persona seed-mean style delta (negative is better)
    style_by_persona: Mapping[str, float]
    general_by_persona: Mapping[str, float]
    admissible: bool
    params: int
    seed_sd: float
    steps_to_90: int | None
    per_example: tuple[float, ...]  # seed-averaged style delta of every hold-out example of every persona, fixed order


@dataclass(frozen=True)
class Selection:
    best: Recipe
    margin: float
    winner: Recipe
    winner_stats: RecipeStats
    non_inferior: tuple[Recipe, ...]
    stats: Mapping[Recipe, RecipeStats]
    boundary: tuple[str, ...]  # grid edges the winner sits on (reported as "not an optimum")


def _steps_to_90(rows: Sequence[Mapping[str, Any]]) -> int | None:
    curves = [r.get("curve_delta_tok_nll") or {} for r in rows]
    keys = sorted({int(k) for c in curves for k in c})
    if not keys:
        return None
    last = str(keys[-1])
    mean = {k: statistics.fmean(c[str(k)] for c in curves if str(k) in c) for k in keys}
    final = mean[keys[-1]]
    if last not in curves[0] or final >= 0:
        return None
    return next((k for k in keys if mean[k] <= 0.9 * final), None)


def recipe_stats(rows: Sequence[Mapping[str, Any]]) -> dict[Recipe, RecipeStats]:
    by: dict[Recipe, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["group"], int(r["rank"]), float(r["lr"]))][r["persona"]].append(r)
    personas = sorted({p for per in by.values() for p in per})
    out: dict[Recipe, RecipeStats] = {}
    for recipe, per in by.items():
        if sorted(per) != personas:
            continue  # a recipe missing a persona is not comparable
        style_p, gen_p, ex, sds = {}, {}, [], []
        for p in personas:
            rs = per[p]
            n = len(rs[0]["style_delta"])
            seed_means = [statistics.fmean(r["style_delta"]) for r in rs]
            style_p[p] = statistics.fmean(seed_means)
            gen_p[p] = statistics.fmean(r["general_delta_rel_pct"] for r in rs)
            sds.append(statistics.pstdev(seed_means) if len(seed_means) > 1 else 0.0)
            ex += [statistics.fmean(r["style_delta"][i] for r in rs) for i in range(n)]
        all_rows = [r for p in personas for r in per[p]]
        out[recipe] = RecipeStats(
            recipe, statistics.fmean(style_p.values()), style_p, gen_p,
            all(g <= GENERAL_LIMIT_PCT for g in gen_p.values()), int(all_rows[0]["trainable_params"]),
            statistics.fmean(sds), _steps_to_90(all_rows), tuple(ex),
        )  # fmt: skip
    return out


def paired_upper(a: Sequence[float], b: Sequence[float], seed: int = 0, n: int = BOOT) -> float:
    """Upper end of the 95% bootstrap CI of mean(a - b) over paired examples."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be equal-length and non-empty")
    d = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)  # noqa: S311 - resampling, not crypto
    means = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return means[int(0.975 * n) - 1]


def select(rows: Sequence[Mapping[str, Any]], grid: Mapping[str, Sequence[Any]] | None = None) -> Selection:
    stats = recipe_stats(rows)
    ok = [s for s in stats.values() if s.admissible]
    if not ok:
        raise ValueError("no recipe keeps the general NLL within the limit on every persona")
    best = min(ok, key=lambda s: (s.style, s.recipe))
    margin = MARGIN_FRAC * abs(best.style)
    ni = [s for s in ok if s is best or paired_upper(s.per_example, best.per_example) < margin]
    winner = min(ni, key=lambda s: (s.params, s.seed_sd, s.steps_to_90 if s.steps_to_90 is not None else 10**9, s.recipe))
    boundary: list[str] = []
    if grid:
        g, rank, lr = winner.recipe
        ranks, lrs = sorted(grid["ranks"]), sorted(grid["lrs"])
        if rank in (ranks[0], ranks[-1]):
            boundary.append(f"rank={rank}")
        if lr in (lrs[0], lrs[-1]):
            boundary.append(f"lr={lr}")
    return Selection(best.recipe, margin, winner.recipe, winner, tuple(sorted(s.recipe for s in ni)), stats, tuple(boundary))


def confirm(winner: Sequence[Mapping[str, Any]], control: Sequence[Mapping[str, Any]], margin_frac: float = MARGIN_FRAC) -> dict[str, Any]:
    """K1b rule: the winner replaces the default only if it is non-inferior to the control and keeps general NLL in limits."""
    w, c = recipe_stats(winner), recipe_stats(control)
    if len(w) != 1 or len(c) != 1:
        raise ValueError("confirm() takes the rows of exactly one winner recipe and one control recipe")
    ws, cs = next(iter(w.values())), next(iter(c.values()))
    margin = margin_frac * abs(cs.style)
    upper = paired_upper(ws.per_example, cs.per_example)
    return {"winner_style": ws.style, "control_style": cs.style, "diff_upper95": upper, "margin": margin,
            "non_inferior": upper < margin, "general_ok": ws.admissible,
            "replace_default": upper < margin and ws.admissible}  # fmt: skip


def pick_budget(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """T1 rule (docs/ml/REPORTS/T1-PREREG.md): the fewest steps not worse than the best admissible budget by the margin.

    A row is one (steps, persona) run with `style_delta` per dev example and `general_delta_rel_pct`."""
    by: dict[int, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r["persona"] in by[int(r["steps"])]:
            raise ValueError(f"duplicate run: steps={r['steps']} persona={r['persona']}")
        by[int(r["steps"])][r["persona"]] = r
    personas = sorted({p for per in by.values() for p in per})
    if any(sorted(per) != personas for per in by.values()):
        raise ValueError("every budget needs every persona")
    style = {k: statistics.fmean(statistics.fmean(per[p]["style_delta"]) for p in personas) for k, per in by.items()}
    ok = [k for k, per in by.items() if all(r["general_delta_rel_pct"] <= GENERAL_LIMIT_PCT for r in per.values())]
    if not ok:
        raise ValueError("no budget keeps the general NLL within the limit on every persona")
    best = min(ok, key=lambda k: (style[k], k))
    margin = MARGIN_FRAC * abs(style[best])
    flat = {k: [x for p in personas for x in by[k][p]["style_delta"]] for k in ok}
    upper = {k: 0.0 if k == best else paired_upper(flat[k], flat[best]) for k in ok}
    steps = min(k for k in ok if k == best or upper[k] < margin)
    return {"steps": steps, "best": best, "margin": margin, "style": style, "upper95": upper, "admissible": sorted(ok),
            "boundary": steps == max(by)}  # fmt: skip
