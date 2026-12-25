package online.getuki.core;

import java.util.Objects;

/**
 * Thermal governor as a pure function, a line-by-line port of {@code uki.runtime.thermal.observe} (8.7, ADR-0014).
 *
 * <p>Heating downshifts immediately; cooling upshifts only after the cooler reading has held for
 * {@code upshiftAfterS}. Duty 0 means: save a checkpoint and pause. The hot-run budget pauses the night before Gate 2
 * would count a run as overheating, and calibrates itself after every run. Must reproduce every
 * {@code tests/golden/governor_*.json} vector (see {@code GoldenTest}).
 */
public final class ThermalGovernor {
    private ThermalGovernor() {}

    /** What the night loop must do until the next reading. */
    public static final class Directive {
        /** Fraction of wall time spent computing; 0 = paused. */
        public final double duty;
        public final boolean saveCheckpoint;
        public final boolean replan;

        public Directive(double duty, boolean saveCheckpoint, boolean replan) {
            this.duty = duty;
            this.saveCheckpoint = saveCheckpoint;
            this.replan = replan;
        }
    }

    /** New state plus directive. */
    public static final class Result {
        public final GovernorState state;
        public final Directive directive;

        Result(GovernorState state, Directive directive) {
            this.state = state;
            this.directive = directive;
        }
    }

    private static double holdS(GovernorConfig cfg, GovernorState gs, double now) {
        Double budget = gs.budget(cfg);
        HotRun hr = gs.hot;
        if (!(cfg.dipGuard && budget != null && cfg.isHot(gs.state) && hr.runStartS != null)) {
            return cfg.upshiftAfterS;
        }
        if (now - hr.runStartS >= budget) {
            return Math.max(cfg.upshiftAfterS, cfg.hotCoolBreakS);
        }
        return cfg.upshiftAfterS;
    }

    private static GovernorState heldState(GovernorConfig cfg, GovernorState gs, String reported, double now) {
        if (reported.equals(gs.state)) {
            GovernorState.Editor e = gs.edit();
            e.coolingSinceS = null;
            e.coolingLevel = null;
            return e.done();
        }
        boolean hotter = cfg.level(reported) > cfg.level(gs.state);
        if (!hotter) {
            boolean rewarmed = gs.coolingLevel != null && cfg.level(reported) > cfg.level(gs.coolingLevel);
            double since = (gs.coolingSinceS == null || rewarmed) ? now : gs.coolingSinceS;
            if (now - since < holdS(cfg, gs, now)) {
                GovernorState.Editor e = gs.edit();
                e.coolingSinceS = since;
                e.coolingLevel = reported;
                return e.done();
            }
        }
        GovernorState.Editor e = gs.edit();
        e.state = reported;
        e.sinceS = now;
        e.coolingSinceS = null;
        e.coolingLevel = null;
        return e.done();
    }

    private static GovernorState pauseUpdate(GovernorConfig cfg, GovernorState gs, String reported, double now) {
        if (!gs.paused) {
            return gs;
        }
        if (gs.budgetPause && cfg.dutyOf(reported) == 0.0) {
            GovernorState.Editor e = gs.edit();
            e.budgetPause = false;
            e.coolSinceS = null;
            gs = e.done();
        }
        boolean stillHot;
        double wait;
        if (gs.budgetPause) {
            stillHot = cfg.isHot(reported);
            wait = Math.max(cfg.hotCoolBreakS, cfg.upshiftAfterS);
        } else {
            stillHot = cfg.level(reported) > 0;
            wait = cfg.criticalResumeAfterS;
        }
        if (stillHot) {
            GovernorState.Editor e = gs.edit();
            e.coolSinceS = null;
            return e.done();
        }
        double coolSince = gs.coolSinceS != null ? gs.coolSinceS : now;
        if (now - coolSince >= wait) {
            GovernorState.Editor e = gs.edit();
            e.paused = false;
            e.coolSinceS = null;
            e.budgetPause = false;
            e.state = reported;
            e.sinceS = now;
            e.coolingSinceS = null;
            e.coolingLevel = null;
            return e.done();
        }
        GovernorState.Editor e = gs.edit();
        e.coolSinceS = coolSince;
        return e.done();
    }

    private static GovernorState calibrate(GovernorConfig cfg, GovernorState gs, double now) {
        HotRun hr = gs.hot;
        if (gs.budgetPausedAtS == null || hr.coolSinceS == null || hr.runStartS == null) {
            return gs;
        }
        if (now - hr.coolSinceS < cfg.hotCoolBreakS) {
            return gs; // a re-heat now would still extend the same run
        }
        if (cfg.targetHotRunS == null) {
            GovernorState.Editor e = gs.edit();
            e.budgetPausedAtS = null;
            return e.done();
        }
        double run = hr.coolSinceS - hr.runStartS;
        Double b = gs.budget(cfg);
        double cur = (b != null && b != 0.0) ? b : cfg.targetHotRunS; // Python: `budget or target`
        double nxt = Math.min(cur * cfg.targetHotRunS / Math.max(run, 1.0), 2 * cur);
        GovernorState.Editor e = gs.edit();
        e.budgetS = Math.min(cfg.targetHotRunS, Math.max(cfg.minHotBudgetS, nxt));
        e.budgetPausedAtS = null;
        e.calibrated = true;
        return e.done();
    }

    private static boolean cautious(GovernorConfig cfg, GovernorState gs) {
        Double lim = cfg.cautiousFirstRunS;
        if (lim == null || cfg.maxHotRunS == null || gs.calibrated) {
            return false;
        }
        return cfg.level(gs.state) == cfg.level(cfg.saveFrom) - 1 && gs.warmUsedS < lim;
    }

    private static GovernorState batteryUpdate(GovernorConfig cfg, GovernorState gs, Double temp, double now) {
        Double g = cfg.batteryGuardC;
        if (g == null || temp == null) {
            return gs;
        }
        boolean hot = !Double.isFinite(temp) || temp >= g;
        if (Double.isFinite(temp) && temp >= g + cfg.batteryStopMarginC) {
            GovernorState.Editor e = gs.edit();
            e.batteryPaused = true;
            e.batteryCoolSinceS = null;
            return e.done();
        }
        if (!gs.batteryPaused) {
            return gs;
        }
        if (hot) {
            GovernorState.Editor e = gs.edit();
            e.batteryCoolSinceS = null;
            return e.done();
        }
        double since = gs.batteryCoolSinceS != null ? gs.batteryCoolSinceS : now;
        GovernorState.Editor e = gs.edit();
        if (now - since >= cfg.upshiftAfterS) {
            e.batteryPaused = false;
            e.batteryCoolSinceS = null;
        } else {
            e.batteryCoolSinceS = since;
        }
        return e.done();
    }

    private static double batteryCap(GovernorConfig cfg, GovernorState gs, Double temp) {
        if (gs.batteryPaused) {
            return 0.0;
        }
        Double g = cfg.batteryGuardC;
        if (g == null || temp == null) {
            return 1.0;
        }
        return (!Double.isFinite(temp) || temp >= g) ? cfg.dutyOf(cfg.saveFrom) : 1.0;
    }

    private static GovernorState warmUpdate(GovernorConfig cfg, GovernorState gs, GovernorState prev, double now) {
        int warm = cfg.level(cfg.saveFrom) - 1;
        double dt = prev.lastObsS == null ? 0.0 : Math.max(0.0, now - prev.lastObsS);
        boolean computing = cfg.level(prev.state) == warm && prev.coolingSinceS == null && !prev.paused
                && !prev.batteryPaused;
        GovernorState.Editor e = gs.edit();
        e.warmUsedS = gs.warmUsedS + (computing ? dt : 0.0);
        e.lastObsS = now;
        return e.done();
    }

    /**
     * One reading.
     *
     * @param headroom Android {@code getThermalHeadroom}: null = the device has no headroom API (no penalty),
     *     NaN = the API exists but cannot say (treated as hot)
     * @param batteryTempC battery temperature in °C, null = no reading, NaN = unreadable (treated as hot)
     */
    public static Result observe(GovernorConfig cfg, GovernorState gs, String reported, Double headroom, double now,
            Double batteryTempC) {
        int prevLevel = cfg.level(gs.state);
        gs = calibrate(cfg, gs, now);
        GovernorState nw = gs.paused ? gs : heldState(cfg, gs, reported, now);
        GovernorState.Editor e = nw.edit();
        e.hot = gs.hot.update(cfg.isHot(reported), now, cfg.hotCoolBreakS);
        nw = e.done();
        if (nw.hot.runStartS != null && !Objects.equals(nw.hot.runStartS, gs.hot.runStartS)) {
            e = nw.edit();
            e.seriousEvents = nw.seriousEvents + 1;
            nw = e.done();
        }
        Double budget = nw.budget(cfg);
        boolean overBudget = budget != null && nw.hot.runS(now) >= budget;
        if (!gs.paused && (cfg.dutyOf(nw.state) == 0.0 || overBudget)) {
            boolean byBudget = overBudget && cfg.dutyOf(nw.state) > 0.0;
            boolean inRun = nw.hot.runStartS != null && nw.hot.coolSinceS == null;
            boolean measure = cfg.maxHotRunS != null && (overBudget || inRun);
            e = nw.edit();
            e.paused = true;
            e.coolSinceS = null;
            e.budgetPause = byBudget;
            e.budgetPausedAtS = measure ? now : null;
            nw = e.done();
        }
        nw = pauseUpdate(cfg, nw, reported, now);
        double duty = nw.paused ? 0.0 : cfg.dutyOf(nw.state);
        duty = Math.min(duty, cfg.dutyOf(reported));
        nw = warmUpdate(cfg, nw, gs, now);
        nw = batteryUpdate(cfg, nw, batteryTempC, now);
        duty = Math.min(duty, batteryCap(cfg, nw, batteryTempC));
        if (cautious(cfg, nw)) {
            duty = Math.min(duty, cfg.dutyOf(cfg.saveFrom));
        }
        if (cfg.preemptiveThrottleAt != null && cfg.preemptiveLevel != null && headroom != null
                && (Double.isNaN(headroom) || headroom > cfg.preemptiveThrottleAt)) {
            duty = Math.min(duty, cfg.dutyOf(cfg.preemptiveLevel));
        }
        boolean becameHot = cfg.level(nw.state) >= cfg.level(cfg.saveFrom) && cfg.level(nw.state) > prevLevel;
        boolean save = (nw.paused && !gs.paused) || becameHot || (nw.batteryPaused && !gs.batteryPaused);
        return new Result(nw, new Directive(duty, save, nw.seriousEvents >= cfg.replanAfterSeriousEvents));
    }

    /** Seconds to sleep after a compute step of {@code stepS} so that compute / wall time == duty. */
    public static double pauseAfterStep(double stepS, double duty) {
        if (!(duty > 0 && duty <= 1)) {
            throw new IllegalArgumentException("duty must be in (0, 1]");
        }
        return stepS * (1 / duty - 1);
    }
}
