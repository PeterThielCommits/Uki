package online.getuki.core;

/**
 * Governor state, a port of {@code uki.runtime.thermal.GovernorState}. Immutable; use {@link #edit()} to derive a
 * changed copy. Nullable numbers are boxed {@link Double}s, exactly where the reference uses {@code float | None}.
 */
public final class GovernorState {
    public final String state; // the level the governor acts on (may lag a cooler report)
    public final double sinceS;
    public final boolean paused;
    public final Double coolSinceS;
    public final int seriousEvents;
    public final Double coolingSinceS;
    public final String coolingLevel;
    public final HotRun hot;
    public final Double budgetS; // null = the configured initial budget
    public final Double budgetPausedAtS;
    public final boolean calibrated;
    public final double warmUsedS;
    public final Double lastObsS;
    public final boolean batteryPaused;
    public final Double batteryCoolSinceS;
    public final boolean budgetPause;

    private GovernorState(Editor e) {
        this.state = e.state;
        this.sinceS = e.sinceS;
        this.paused = e.paused;
        this.coolSinceS = e.coolSinceS;
        this.seriousEvents = e.seriousEvents;
        this.coolingSinceS = e.coolingSinceS;
        this.coolingLevel = e.coolingLevel;
        this.hot = e.hot;
        this.budgetS = e.budgetS;
        this.budgetPausedAtS = e.budgetPausedAtS;
        this.calibrated = e.calibrated;
        this.warmUsedS = e.warmUsedS;
        this.lastObsS = e.lastObsS;
        this.batteryPaused = e.batteryPaused;
        this.batteryCoolSinceS = e.batteryCoolSinceS;
        this.budgetPause = e.budgetPause;
    }

    /** Current hot-run budget: the calibrated one, else the configured initial one (may be null = off). */
    public Double budget(GovernorConfig cfg) {
        return budgetS != null ? budgetS : cfg.maxHotRunS;
    }

    /**
     * Start of a night. {@code carriedBudgetS}: the calibrated budget of the previous night on this device, clamped
     * to the configured floor..target (null = none).
     */
    public static GovernorState start(GovernorConfig cfg, String reported, double now, Double carriedBudgetS) {
        Double carried = null;
        if (carriedBudgetS != null && cfg.maxHotRunS != null && cfg.targetHotRunS != null) {
            if (!Double.isFinite(carriedBudgetS)) {
                throw new IllegalArgumentException("carried_budget_s must be finite");
            }
            carried = Math.min(cfg.targetHotRunS, Math.max(cfg.minHotBudgetS, carriedBudgetS));
        }
        Editor e = new Editor();
        e.state = reported;
        e.sinceS = now;
        e.paused = cfg.dutyOf(reported) == 0.0;
        e.budgetS = carried;
        return e.done();
    }

    public Editor edit() {
        Editor e = new Editor();
        e.state = state;
        e.sinceS = sinceS;
        e.paused = paused;
        e.coolSinceS = coolSinceS;
        e.seriousEvents = seriousEvents;
        e.coolingSinceS = coolingSinceS;
        e.coolingLevel = coolingLevel;
        e.hot = hot;
        e.budgetS = budgetS;
        e.budgetPausedAtS = budgetPausedAtS;
        e.calibrated = calibrated;
        e.warmUsedS = warmUsedS;
        e.lastObsS = lastObsS;
        e.batteryPaused = batteryPaused;
        e.batteryCoolSinceS = batteryCoolSinceS;
        e.budgetPause = budgetPause;
        return e;
    }

    /** Mutable copy used while computing the next state. */
    public static final class Editor {
        public String state;
        public double sinceS;
        public boolean paused;
        public Double coolSinceS;
        public int seriousEvents;
        public Double coolingSinceS;
        public String coolingLevel;
        public HotRun hot = HotRun.EMPTY;
        public Double budgetS;
        public Double budgetPausedAtS;
        public boolean calibrated;
        public double warmUsedS;
        public Double lastObsS;
        public boolean batteryPaused;
        public Double batteryCoolSinceS;
        public boolean budgetPause;

        public GovernorState done() {
            return new GovernorState(this);
        }
    }
}
