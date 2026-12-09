"""Review 3: reaching a zero-duty state during a hot-run budget pause hands the pause to the critical rule."""

from uki.runtime.thermal import ANDROID, IOS, GovernorConfig, GovernorState, observe


def _run(cfg: GovernorConfig, trace: list[tuple[float, str]]) -> list[tuple[float, float, GovernorState]]:
    gs = GovernorState.start(cfg, trace[0][1], 0.0)
    out = []
    for t, rep in trace:
        gs, d = observe(cfg, gs, rep, None, t)
        out.append((t, d.duty, gs))
    return out


def _trace(hot: str, critical: str, cool: str, coolest: str) -> list[tuple[float, str]]:
    head = [(0.0, coolest), (30.0, hot), (60.0, hot), (90.0, hot), (120.0, critical), (150.0, critical)]
    return head + [(float(t), cool) for t in range(180, 900, 30)] + [(float(t), coolest) for t in range(900, 1600, 30)]


def test_critical_during_budget_pause_waits_for_coolest_state() -> None:
    res = _run(IOS, _trace("serious", "critical", "fair", "nominal"))
    assert res[3][2].paused and res[3][2].budget_pause  # t=90: budget pause
    assert not res[4][2].budget_pause  # t=120: critical -> the critical rule owns the pause
    assert all(duty == 0.0 for t, duty, _ in res if 120 <= t < 900)  # "fair" is not enough to resume
    first = next(t for t, duty, _ in res if t > 150 and duty > 0)
    assert first >= 900 + IOS.critical_resume_after_s


def test_android_critical_during_budget_pause_too() -> None:
    res = _run(ANDROID, _trace("severe", "critical", "moderate", "none"))
    assert any(gs.budget_pause for _, _, gs in res)
    first = next(t for t, duty, _ in res if t > 150 and duty > 0)
    assert first >= 900 + ANDROID.critical_resume_after_s


def test_budget_pause_without_critical_still_resumes_after_cool_break() -> None:
    trace = [(0.0, "nominal"), (30.0, "serious"), (60.0, "serious"), (90.0, "serious")]
    trace += [(float(t), "fair") for t in range(120, 800, 30)]
    res = _run(IOS, trace)
    first = next(t for t, duty, _ in res if t > 90 and duty > 0)
    assert first == 120 + max(IOS.hot_cool_break_s, IOS.upshift_after_s)
