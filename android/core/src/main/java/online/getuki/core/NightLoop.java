package online.getuki.core;

import java.io.IOException;

/**
 * The night loop (protocol 9.2), platform-free so whole nights can be tested on the JVM: every 30 s read the device,
 * sign the finished interval, check the power policy, ask the governor for a duty, persist, then compute at that duty
 * until the next reading. Mirrors the Python reference: the policy stops the night the moment a condition breaks
 * (PowerPolicy), the governor owns heat (ThermalGovernor), and a killed night continues from its record with the
 * lost interval signed at zero throughput.
 */
public final class NightLoop {
    public static final double SAMPLE_S = 30.0; // soak protocol cadence (uki.eval.gate2 SAMPLE_S)
    public static final int CHECKPOINT_EVERY = 10; // samples (5 min) between routine engine checkpoints
    /**
     * A new interval starts only if it ends this much before the window: Gate 2 counts a night longer than its window
     * as failed (span = last t_s + 30 s), and a restart after a kill shifts the cadence, so the end must not depend
     * on where the 30 s grid happens to fall. 5 s absorbs timer overshoot.
     */
    public static final double END_MARGIN_S = 5.0;

    /** One device reading. */
    public static final class Reading {
        public final String thermalState;
        public final Double headroom; // null = no headroom API; NaN = the API cannot say now (treated as hot)
        public final Double batteryTempC; // null = no reading
        public final double batteryPct;
        public final boolean charging;
        public final boolean userIdle;
        public final boolean powerSave;
        public final double freeStorageGb;
        public final double rssMb;

        public Reading(String thermalState, Double headroom, Double batteryTempC, double batteryPct, boolean charging,
                boolean userIdle, boolean powerSave, double freeStorageGb, double rssMb) {
            this.thermalState = thermalState;
            this.headroom = headroom;
            this.batteryTempC = batteryTempC;
            this.batteryPct = batteryPct;
            this.charging = charging;
            this.userIdle = userIdle;
            this.powerSave = powerSave;
            this.freeStorageGb = freeStorageGb;
            this.rssMb = rssMb;
        }
    }

    public interface Device {
        Reading read();
    }

    public interface Clock {
        long nowMs();

        void sleepMs(long ms) throws InterruptedException;

        /** Monotonic seconds for measuring a step. */
        double monotonicS();
    }

    public interface Compute {
        /** One step; returns the tokens it processed. */
        long step() throws IOException;

        void checkpoint() throws IOException;
    }

    public interface Store {
        void save(NightRecord r) throws IOException;
    }

    public interface Listener {
        void running(String thermalState, double duty, long tokens, double elapsedS);
    }

    /** How the night ended; {@code json} is null when it ended before two samples (no valid log). */
    public static final class Result {
        public final boolean completed;
        public final String abortReason;
        public final double minutes;
        public final long tokens;
        public final String json;
        public final String chainHead;
        public final GovernorState governor;

        Result(boolean completed, String abortReason, double minutes, long tokens, String json, String chainHead,
                GovernorState governor) {
            this.completed = completed;
            this.abortReason = abortReason;
            this.minutes = minutes;
            this.tokens = tokens;
            this.json = json;
            this.chainHead = chainHead;
            this.governor = governor;
        }
    }

    private final GovernorConfig cfg;
    private final PowerPolicy policy;
    private final Device device;
    private final Clock clock;
    private final Compute compute;
    private final Store store;
    private final SoakLog.Signer signer;
    private final Listener listener;
    public volatile boolean cancelled;
    public volatile boolean osExpiring;

    public NightLoop(GovernorConfig cfg, PowerPolicy policy, Device device, Clock clock, Compute compute, Store store,
            SoakLog.Signer signer, Listener listener) {
        this.cfg = cfg;
        this.policy = policy;
        this.device = device;
        this.clock = clock;
        this.compute = compute;
        this.store = store;
        this.signer = signer;
        this.listener = listener;
    }

    private double elapsedS(NightRecord r) {
        return Math.max(0.0, (clock.nowMs() - r.startedEpochMs) / 1000.0);
    }

    /** Runs (or, with {@code resumed}, continues) the night to its end. */
    public Result run(NightRecord r, boolean resumed) throws IOException, InterruptedException {
        SoakLog.Recorder rec = r.recorder();
        if (resumed && r.pending != null) {
            // the process died inside this interval: its compute is lost, so it is signed with zero throughput
            SoakLog.Sample s = r.pending.toSample(0.0);
            rec.add(s);
            r.samples.add(s);
            r.pending = null;
        }
        int sinceCheckpoint = 0;
        while (true) {
            double t = elapsedS(r);
            Reading p = device.read();
            if (r.pending != null && t > r.pending.t) {
                double dt = t - r.pending.t;
                SoakLog.Sample s = r.pending.toSample((r.tokens - r.pending.tokensAtStart) / dt);
                rec.add(s);
                r.samples.add(s);
                r.pending = null;
            }
            if (r.tokens >= r.meta.plannedTokens) {
                return finish(r, rec, true, null);
            }
            boolean nextFits = t + SAMPLE_S <= r.windowS - END_MARGIN_S;
            String code = policy.check(new PowerPolicy.Snapshot(p.charging, p.userIdle, p.batteryPct, p.powerSave,
                    p.freeStorageGb, nextFits, cancelled, osExpiring));
            if (code == null && rec.samples().size() >= SoakLog.MAX_SAMPLES - 1) {
                code = PowerPolicy.E_WINDOW_EXHAUSTED;
            }
            if (code != null) {
                return finish(r, rec, false, code);
            }
            ThermalGovernor.Result g = ThermalGovernor.observe(cfg, r.governor, p.thermalState, p.headroom, t,
                    p.batteryTempC);
            r.governor = g.state;
            if (g.directive.saveCheckpoint || ++sinceCheckpoint >= CHECKPOINT_EVERY) {
                compute.checkpoint();
                sinceCheckpoint = 0;
            }
            r.pending = new NightRecord.Pending(t, p.thermalState, p.headroom, p.batteryTempC, p.batteryPct,
                    p.charging, p.rssMb, g.directive.duty, r.tokens);
            store.save(r);
            listener.running(p.thermalState, g.directive.duty, r.tokens, t);
            computeUntil(r, t + SAMPLE_S, g.directive.duty);
        }
    }

    private void computeUntil(NightRecord r, double until, double duty) throws IOException, InterruptedException {
        while (!cancelled && !osExpiring) {
            double left = until - elapsedS(r);
            if (left <= 0) {
                return;
            }
            if (duty <= 0) {
                clock.sleepMs((long) Math.ceil(Math.min(1.0, left) * 1000));
                continue;
            }
            double t0 = clock.monotonicS();
            r.tokens += compute.step();
            double stepS = clock.monotonicS() - t0;
            double pause = Math.min(ThermalGovernor.pauseAfterStep(stepS, duty), until - elapsedS(r));
            if (pause > 0) {
                clock.sleepMs((long) Math.ceil(pause * 1000));
            }
        }
    }

    private Result finish(NightRecord r, SoakLog.Recorder rec, boolean completed, String code) throws IOException {
        double minutes = elapsedS(r) / 60.0;
        if (rec.samples().size() < 2) {
            return new Result(completed, code, minutes, r.tokens, null, null, r.governor);
        }
        compute.checkpoint();
        SoakLog.Outcome o = new SoakLog.Outcome(completed, minutes, r.tokens, completed ? null : code);
        String json = rec.finishJson(o, signer);
        return new Result(completed, code, minutes, r.tokens, json, rec.chainHeadHex(), r.governor);
    }
}
