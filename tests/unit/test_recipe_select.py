"""K1 selection rule (docs/ml/REPORTS/K1-PREREG.md): admissibility, margin, tie-breaks, confirm."""

import pytest

from uki.eval.recipe_select import GENERAL_LIMIT_PCT, confirm, paired_upper, pick_budget, recipe_stats, select

N = 12


def row(group, rank, lr, persona, seed, style, gen=0.0, params=None, curve=None):
    return {"group": group, "rank": rank, "lr": lr, "persona": persona, "seed": seed,
            "style_delta": [style + 0.01 * ((i * 7 + seed) % 3 - 1) for i in range(N)],
            "general_delta_rel_pct": gen, "trainable_params": params or rank * 1000,
            "curve_delta_tok_nll": curve or {}}  # fmt: skip


def rows_for(recipe, style, gen=0.0, params=None, curve=None):
    g, r, lr = recipe
    return [row(g, r, lr, p, s, style, gen, params, curve) for p in ("p0", "p3") for s in (1, 2)]


def test_cheapest_non_inferior_recipe_wins():
    rows = rows_for(("all", 16, 1e-4), -3.0) + rows_for(("all", 8, 1e-4), -2.95) + rows_for(("all", 4, 1e-4), -2.0)
    sel = select(rows)
    assert sel.best == ("all", 16, 1e-4)
    assert sel.winner == ("all", 8, 1e-4)  # within 5% of 3.0 and fewer parameters
    assert ("all", 4, 1e-4) not in sel.non_inferior


def test_general_nll_over_the_limit_on_any_persona_disqualifies():
    good = rows_for(("all", 8, 1e-4), -2.0)
    bad = [row("all", 16, 3e-4, "p0", s, -3.5, GENERAL_LIMIT_PCT + 0.1) for s in (1, 2)] + [
        row("all", 16, 3e-4, "p3", s, -3.5, 0.0) for s in (1, 2)
    ]
    sel = select(good + bad)
    assert sel.winner == ("all", 8, 1e-4)
    assert not sel.stats[("all", 16, 3e-4)].admissible


def test_no_admissible_recipe_is_an_error():
    with pytest.raises(ValueError, match="no recipe"):
        select(rows_for(("all", 8, 1e-4), -2.0, gen=9.0))


def test_recipe_missing_a_persona_is_not_compared():
    rows = rows_for(("all", 8, 1e-4), -2.0) + [row("mlp", 4, 1e-4, "p0", 1, -9.0)]
    assert ("mlp", 4, 1e-4) not in recipe_stats(rows)


def test_tie_on_parameters_prefers_fewer_steps_to_90_percent():
    fast = {"5": -1.9, "10": -2.0, "40": -2.0}
    slow = {"5": -0.5, "10": -1.0, "40": -2.0}
    rows = rows_for(("attn", 8, 1e-4), -2.0, params=500, curve=slow) + rows_for(("attn", 8, 3e-4), -2.0, params=500, curve=fast)
    sel = select(rows)
    assert sel.winner == ("attn", 8, 3e-4)
    assert sel.winner_stats.steps_to_90 == 5


def test_winner_on_grid_edge_is_flagged():
    sel = select(rows_for(("all", 4, 1e-4), -2.0), grid={"ranks": [4, 8], "lrs": [1e-4, 3e-4]})
    assert set(sel.boundary) == {"rank=4", "lr=0.0001"}


def test_paired_upper_is_deterministic_and_validates():
    a, b = [0.0, 0.1, 0.2, 0.3], [0.1, 0.1, 0.1, 0.1]
    assert paired_upper(a, b, seed=3) == paired_upper(a, b, seed=3)
    with pytest.raises(ValueError):
        paired_upper([], [])


def test_confirm_replaces_only_when_non_inferior():
    ctrl = rows_for(("all", 16, 1e-4), -3.0, params=10_000)
    same = rows_for(("all", 8, 1e-4), -3.0, params=5_000)
    worse = rows_for(("all", 4, 1e-4), -1.0, params=2_500)
    assert confirm(same, ctrl)["replace_default"] is True
    assert confirm(worse, ctrl)["replace_default"] is False
    with pytest.raises(ValueError):
        confirm(same + worse, ctrl)


def budget(steps, style, gen=0.0):
    return [{**row("all", 16, 3e-4, p, 42, style, gen), "steps": steps} for p in ("p0", "p3")]


def test_budget_is_the_fewest_steps_within_the_margin_of_the_best():
    got = pick_budget(budget(40, -2.0) + budget(120, -2.95) + budget(240, -3.0) + budget(480, -2.8))
    assert (got["best"], got["steps"], got["boundary"]) == (240, 120, False)


def test_budget_on_the_edge_of_the_grid_is_flagged():
    got = pick_budget(budget(40, -2.0) + budget(120, -3.0))
    assert (got["steps"], got["boundary"]) == (120, True)


def test_budget_that_forgets_is_not_admissible():
    got = pick_budget(budget(40, -2.0) + budget(120, -3.0, GENERAL_LIMIT_PCT + 0.1))
    assert (got["steps"], got["admissible"]) == (40, [40])
    with pytest.raises(ValueError, match="no budget"):
        pick_budget(budget(40, -2.0, GENERAL_LIMIT_PCT + 0.1))


def test_budget_needs_every_persona_exactly_once():
    with pytest.raises(ValueError, match="every persona"):
        pick_budget(budget(40, -2.0) + budget(120, -3.0)[:1])
    with pytest.raises(ValueError, match="duplicate"):
        pick_budget(budget(40, -2.0) * 2)
