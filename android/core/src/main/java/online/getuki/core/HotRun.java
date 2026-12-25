package online.getuki.core;

/**
 * Online hot-run tracker (ADR-0014), a port of {@code uki.runtime.hotrun.HotRun}.
 *
 * <p>A hot run is wall-clock time at or above the hot level; cool dips shorter than {@code coolBreakS} do not end it.
 * Immutable: {@link #update} returns a new tracker.
 */
public final class HotRun {
    public static final double DEFAULT_COOL_BREAK_S = 300.0;
    public static final HotRun EMPTY = new HotRun(null, null);

    /** Start of the current run, or null while no run has started. */
    public final Double runStartS;
    /** First cool reading after the last hot one, or null while hot. */
    public final Double coolSinceS;

    public HotRun(Double runStartS, Double coolSinceS) {
        this.runStartS = runStartS;
        this.coolSinceS = coolSinceS;
    }

    private static void check(double coolBreakS) {
        if (!(coolBreakS >= 0)) {
            throw new IllegalArgumentException("cool_break_s must be >= 0");
        }
    }

    public HotRun update(boolean hot, double now, double coolBreakS) {
        check(coolBreakS);
        if (!hot) {
            if (runStartS != null && coolSinceS == null) {
                return new HotRun(runStartS, now);
            }
            return this;
        }
        double gap = coolSinceS == null ? 0.0 : now - coolSinceS;
        if (runStartS == null || (gap > 0 && gap >= coolBreakS)) {
            return new HotRun(now, null);
        }
        return new HotRun(runStartS, null);
    }

    /** Length of the current hot run at {@code now} (0 while cool). */
    public double runS(double now) {
        if (runStartS == null || coolSinceS != null) {
            return 0.0;
        }
        return now - runStartS;
    }
}
