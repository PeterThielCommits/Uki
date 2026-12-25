package online.getuki.core;

import java.util.ArrayList;
import java.util.List;

/**
 * Everything a night needs to survive the OS killing the process: meta, the samples signed so far, the governor
 * state, the pending (not yet measured) interval and the token count. The platform persists it after every sample.
 */
public final class NightRecord {
    public final SoakLog.Meta meta;
    public final String keyId;
    public final long startedEpochMs;
    public final double windowS;
    public final List<SoakLog.Sample> samples = new ArrayList<>();
    public GovernorState governor;
    public Pending pending;
    public long tokens;

    public NightRecord(SoakLog.Meta meta, String keyId, long startedEpochMs, double windowS, GovernorState governor) {
        if (!(windowS > 0)) {
            throw new IllegalArgumentException("window must be > 0");
        }
        this.meta = meta;
        this.keyId = keyId;
        this.startedEpochMs = startedEpochMs;
        this.windowS = windowS;
        this.governor = governor;
    }

    /** The interval [t, next sample) as decided at its start; its throughput is measured at its end. */
    public static final class Pending {
        public final double t;
        public final String thermalState;
        public final Double headroom;
        public final Double batteryTempC;
        public final double batteryPct;
        public final boolean charging;
        public final double rssMb;
        public final double duty;
        public final long tokensAtStart;

        public Pending(double t, String thermalState, Double headroom, Double batteryTempC, double batteryPct,
                boolean charging, double rssMb, double duty, long tokensAtStart) {
            this.t = t;
            this.thermalState = thermalState;
            this.headroom = headroom;
            this.batteryTempC = batteryTempC;
            this.batteryPct = batteryPct;
            this.charging = charging;
            this.rssMb = rssMb;
            this.duty = duty;
            this.tokensAtStart = tokensAtStart;
        }

        /**
         * The signed sample. The log has no NaN: a headroom the API could not give is logged as missing (the governor
         * already treated it as hot when it chose the duty).
         */
        public SoakLog.Sample toSample(double tokensPerS) {
            Double h = headroom == null || headroom.isNaN() ? null : headroom;
            return new SoakLog.Sample(t, Math.max(0.0, tokensPerS), thermalState, h, batteryTempC, batteryPct,
                    charging, rssMb, duty);
        }
    }

    public SoakLog.Recorder recorder() {
        SoakLog.Recorder r = new SoakLog.Recorder(meta, keyId);
        for (SoakLog.Sample s : samples) {
            r.add(s);
        }
        return r;
    }

    /** Deep enough copy for a store that keeps snapshots (samples, governor state and pending are immutable). */
    public NightRecord copy() {
        NightRecord c = new NightRecord(meta, keyId, startedEpochMs, windowS, governor);
        c.samples.addAll(samples);
        c.pending = pending;
        c.tokens = tokens;
        return c;
    }
}
