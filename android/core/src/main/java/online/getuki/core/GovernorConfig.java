package online.getuki.core;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Thermal governor configuration, a port of {@code uki.runtime.thermal.GovernorConfig} (8.7, ADR-0014).
 *
 * <p>Defaults and the {@link #ANDROID} / {@link #IOS} presets must stay equal to the Python reference: the golden
 * vectors in {@code tests/golden/governor_*.json} are generated from it. Values marked [PROPOSAL] there are still
 * proposals until Gate 2 data fixes them.
 */
public final class GovernorConfig {
    public final List<String> levels; // coolest -> hottest
    public final Map<String, Double> duty;
    public final String saveFrom;
    public final double upshiftAfterS;
    public final double criticalResumeAfterS;
    public final Double preemptiveThrottleAt;
    public final String preemptiveLevel;
    public final int replanAfterSeriousEvents;
    public final Double maxHotRunS;
    public final double hotCoolBreakS;
    public final Double targetHotRunS;
    public final double minHotBudgetS;
    public final Double cautiousFirstRunS;
    public final Double batteryGuardC;
    public final double batteryStopMarginC;
    public final boolean dipGuard;

    private GovernorConfig(Builder b) {
        this.levels = Collections.unmodifiableList(Arrays.asList(b.levels));
        this.duty = Collections.unmodifiableMap(new LinkedHashMap<>(b.duty));
        this.saveFrom = b.saveFrom;
        this.upshiftAfterS = b.upshiftAfterS;
        this.criticalResumeAfterS = b.criticalResumeAfterS;
        this.preemptiveThrottleAt = b.preemptiveThrottleAt;
        this.preemptiveLevel = b.preemptiveLevel;
        this.replanAfterSeriousEvents = b.replanAfterSeriousEvents;
        this.maxHotRunS = b.maxHotRunS;
        this.hotCoolBreakS = b.hotCoolBreakS;
        this.targetHotRunS = b.targetHotRunS;
        this.minHotBudgetS = b.minHotBudgetS;
        this.cautiousFirstRunS = b.cautiousFirstRunS;
        this.batteryGuardC = b.batteryGuardC;
        this.batteryStopMarginC = b.batteryStopMarginC;
        this.dipGuard = b.dipGuard;
        validate();
    }

    private void validate() {
        if (maxHotRunS != null && !(maxHotRunS > 0)) {
            throw new IllegalArgumentException("max_hot_run_s must be > 0 or None");
        }
        if (!(hotCoolBreakS >= 0)) {
            throw new IllegalArgumentException("hot_cool_break_s must be >= 0");
        }
        if (maxHotRunS != null && criticalResumeAfterS < hotCoolBreakS) {
            throw new IllegalArgumentException("critical_resume_after_s must be >= hot_cool_break_s");
        }
        if (cautiousFirstRunS != null && !(Double.isFinite(cautiousFirstRunS) && cautiousFirstRunS >= 0)) {
            throw new IllegalArgumentException("cautious_first_run_s must be finite >= 0 or None");
        }
        if (!(Double.isFinite(batteryStopMarginC) && batteryStopMarginC > 0)) {
            throw new IllegalArgumentException("battery_stop_margin_c must be finite > 0");
        }
        if (batteryGuardC != null && !Double.isFinite(batteryGuardC)) {
            throw new IllegalArgumentException("battery_guard_c must be finite or None");
        }
        if (targetHotRunS != null && !(targetHotRunS >= minHotBudgetS && minHotBudgetS > 0)) {
            throw new IllegalArgumentException("need target_hot_run_s >= min_hot_budget_s > 0");
        }
    }

    public boolean isHot(String state) {
        return level(state) >= level(saveFrom);
    }

    /** Index of a state; unknown states count as the hottest. */
    public int level(String state) {
        int i = levels.indexOf(state);
        return i >= 0 ? i : levels.size() - 1;
    }

    public double dutyOf(String state) {
        Double d = duty.get(state);
        return d == null ? 0.0 : d;
    }

    public Builder toBuilder() {
        Builder b = new Builder(levels.toArray(new String[0]), duty, saveFrom);
        b.upshiftAfterS = upshiftAfterS;
        b.criticalResumeAfterS = criticalResumeAfterS;
        b.preemptiveThrottleAt = preemptiveThrottleAt;
        b.preemptiveLevel = preemptiveLevel;
        b.replanAfterSeriousEvents = replanAfterSeriousEvents;
        b.maxHotRunS = maxHotRunS;
        b.hotCoolBreakS = hotCoolBreakS;
        b.targetHotRunS = targetHotRunS;
        b.minHotBudgetS = minHotBudgetS;
        b.cautiousFirstRunS = cautiousFirstRunS;
        b.batteryGuardC = batteryGuardC;
        b.batteryStopMarginC = batteryStopMarginC;
        b.dipGuard = dipGuard;
        return b;
    }

    private static Map<String, Double> duties(Object... kv) {
        Map<String, Double> m = new LinkedHashMap<>();
        for (int i = 0; i < kv.length; i += 2) {
            m.put((String) kv[i], (Double) kv[i + 1]);
        }
        return m;
    }

    public static final GovernorConfig IOS = new Builder(
            new String[] {"nominal", "fair", "serious", "critical"},
            duties("nominal", 1.0, "fair", 0.75, "serious", 0.30, "critical", 0.0),
            "serious").build();

    public static final GovernorConfig ANDROID;

    static {
        Builder b = new Builder(
                new String[] {"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"},
                duties("none", 1.0, "light", 1.0, "moderate", 0.7, "severe", 0.3, "critical", 0.0,
                        "emergency", 0.0, "shutdown", 0.0),
                "severe");
        b.preemptiveThrottleAt = 0.9;
        b.preemptiveLevel = "moderate";
        b.batteryGuardC = 40.5; // [PROPOSAL] Z (42 °C) − 1.5 °C, ADR-0014 add. 3
        ANDROID = b.build();
    }

    /** Mutable builder with the reference defaults. */
    public static final class Builder {
        final String[] levels;
        final Map<String, Double> duty;
        final String saveFrom;
        public double upshiftAfterS = 120.0;
        public double criticalResumeAfterS = 600.0;
        public Double preemptiveThrottleAt = null;
        public String preemptiveLevel = null;
        public int replanAfterSeriousEvents = 2;
        public Double maxHotRunS = 60.0;
        public double hotCoolBreakS = HotRun.DEFAULT_COOL_BREAK_S;
        public Double targetHotRunS = 300.0;
        public double minHotBudgetS = 60.0;
        public Double cautiousFirstRunS = 300.0;
        public Double batteryGuardC = null;
        public double batteryStopMarginC = 0.5;
        public boolean dipGuard = true;

        public Builder(String[] levels, Map<String, Double> duty, String saveFrom) {
            this.levels = levels.clone();
            this.duty = new LinkedHashMap<>(duty);
            this.saveFrom = saveFrom;
        }

        public GovernorConfig build() {
            return new GovernorConfig(this);
        }
    }
}
