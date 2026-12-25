package online.getuki.core;

/**
 * Port of {@code uki.runtime.power.PowerPolicy} (I-4, 8.7): checked before EVERY compute chunk, not only at start.
 * Returns the first violated closed A.7 error code, or null when the night may compute.
 */
public final class PowerPolicy {
    public static final String E_CANCELLED_BY_USER = "E_CANCELLED_BY_USER";
    public static final String E_OS_EXPIRED = "E_OS_EXPIRED";
    public static final String E_NOT_CHARGING = "E_NOT_CHARGING";
    public static final String E_USER_ACTIVE = "E_USER_ACTIVE";
    public static final String E_LOW_BATTERY = "E_LOW_BATTERY";
    public static final String E_LOW_STORAGE = "E_LOW_STORAGE";
    public static final String E_WINDOW_EXHAUSTED = "E_WINDOW_EXHAUSTED";

    public final double minBatteryPct;
    public final double minFreeStorageGb;

    public PowerPolicy() {
        this(30.0, 2.0); // [PROPOSAL] 8.7
    }

    public PowerPolicy(double minBatteryPct, double minFreeStorageGb) {
        if (!(minBatteryPct >= 0 && minBatteryPct <= 100) || !Double.isFinite(minFreeStorageGb)
                || minFreeStorageGb < 0) {
            throw new IllegalArgumentException("invalid PowerPolicy thresholds");
        }
        this.minBatteryPct = minBatteryPct;
        this.minFreeStorageGb = minFreeStorageGb;
    }

    /** One reading of the device's power situation. */
    public static final class Snapshot {
        public final boolean charging;
        public final boolean userIdle;
        public final double batteryPct;
        public final boolean lowPowerMode;
        public final double freeStorageGb;
        public final boolean inWindow;
        public final boolean cancelled;
        public final boolean osExpiring; // Service.onTimeout / BGTask expirationHandler

        public Snapshot(boolean charging, boolean userIdle, double batteryPct, boolean lowPowerMode,
                double freeStorageGb, boolean inWindow, boolean cancelled, boolean osExpiring) {
            if (!(batteryPct >= 0 && batteryPct <= 100)) {
                throw new IllegalArgumentException("battery_pct out of range");
            }
            if (!Double.isFinite(freeStorageGb) || freeStorageGb < 0) {
                throw new IllegalArgumentException("free_storage_gb must be finite and >= 0");
            }
            this.charging = charging;
            this.userIdle = userIdle;
            this.batteryPct = batteryPct;
            this.lowPowerMode = lowPowerMode;
            this.freeStorageGb = freeStorageGb;
            this.inWindow = inWindow;
            this.cancelled = cancelled;
            this.osExpiring = osExpiring;
        }
    }

    public String check(Snapshot s) {
        if (s.cancelled) return E_CANCELLED_BY_USER;
        if (s.osExpiring) return E_OS_EXPIRED;
        if (!s.charging) return E_NOT_CHARGING;
        if (!s.userIdle) return E_USER_ACTIVE;
        if (s.batteryPct < minBatteryPct || s.lowPowerMode) return E_LOW_BATTERY;
        if (s.freeStorageGb < minFreeStorageGb) return E_LOW_STORAGE;
        if (!s.inWindow) return E_WINDOW_EXHAUSTED;
        return null;
    }
}
