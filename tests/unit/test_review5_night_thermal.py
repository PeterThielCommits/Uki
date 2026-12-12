"""Review 5: a TRAIN over several windows gets each window's deadline; the thermal upshift timer restarts on re-warming."""

from pathlib import Path

from uki.runtime.night import PHASES, NightBudget, NightContext, NightRunner, PhaseOutcome


# --- night: a TRAIN that needs several windows gets each window's own deadline --------------------------------------
def test_train_resumed_in_a_later_window_gets_a_fresh_deadline(tmp_path: Path) -> None:
    now = [0.0]
    deadlines: list[float] = []
    calls = {"n": 0}

    def train(ctx: NightContext) -> PhaseOutcome:
        deadlines.append(ctx.train_deadline_s)
        calls["n"] += 1
        return PhaseOutcome(calls["n"] > 1)  # needs two windows

    phases = {p: (lambda _c: PhaseOutcome(True)) for p in PHASES}
    phases["TRAIN"] = train
    budget = NightBudget()
    runner = NightRunner(tmp_path / "state.json", phases, budget, lambda: now[0])
    first = runner.run("n1")
    assert first["abort_reason"] == "E_WINDOW_EXHAUSTED"
    now[0] = 86_400.0  # the next night's window
    second = runner.run("n1")
    assert second["abort_reason"] is None and second["completed"] == list(PHASES)
    span = (budget.window_min - budget.guard_min - budget.finalize_min - budget.reserve_min) * 60
    assert deadlines == [span, 86_400.0 + span]


def test_restart_inside_the_same_window_keeps_its_deadline(tmp_path: Path) -> None:
    now = [0.0]
    deadlines: list[float] = []

    def train(ctx: NightContext) -> PhaseOutcome:
        deadlines.append(ctx.train_deadline_s)
        return PhaseOutcome(len(deadlines) > 1)

    phases = {p: (lambda _c: PhaseOutcome(True)) for p in PHASES}
    phases["TRAIN"] = train
    runner = NightRunner(tmp_path / "state.json", phases, NightBudget(), lambda: now[0])
    runner.run("n1")
    now[0] = 600.0  # killed and relaunched ten minutes later: still the first window
    runner.run("n1")
    assert deadlines[0] == deadlines[1]


# --- thermal: the upshift waits for the cooler reading to hold; a re-warming reading restarts the timer ---------------
def test_rewarming_reading_restarts_the_upshift_timer() -> None:
    from dataclasses import replace

    from uki.runtime.thermal import IOS, GovernorState, observe

    cfg = replace(IOS, max_hot_run_s=None, target_hot_run_s=None, cautious_first_run_s=None)
    gs = GovernorState.start(cfg, "serious", 0.0)
    duties = {}
    for t, rep in ((10, "nominal"), (60, "fair"), (100, "fair"), (131, "nominal"), (180, "nominal")):
        gs, d = observe(cfg, gs, rep, None, float(t))
        duties[t] = (gs.state, d.duty)
    assert duties[131] == ("serious", cfg.duty["serious"])  # cooling has held only since t=60 (the fair reading)
    assert duties[180][0] == "nominal"  # 120 s after t=60: the upshift is due
