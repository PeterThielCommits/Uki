package online.getuki.core;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;

/**
 * Tamper-evident soak logs (ADR-0015), a port of the device side of {@code uki.runtime.soaklog}.
 *
 * <p>Every sample becomes a fixed-format text line, the lines are chained with SHA-256 from a meta line, and the
 * chain head plus an outcome line is MACed with HMAC-SHA256 under a per-device key (Android Keystore on the phone,
 * see {@link Signer}). The lab verifies with {@code uki.runtime.soaklog.verify} and analyzes with
 * {@code uki bench --suite gate2-analyze}. Numbers are rounded to their signed precision before they are chained,
 * and written to JSON in exactly that text, so the analyzer reads what was signed.
 */
public final class SoakLog {
    private SoakLog() {}

    public static final String ALG = "hmac-sha256-chain-v1";
    public static final String MANIFEST_ALG = "hmac-sha256-manifest-v1";
    public static final String PROTOCOL = "9.2-v1";
    public static final int MAX_SAMPLES = 5000;
    static final byte[] DOMAIN = "uki-soak-v1\u0000".getBytes(StandardCharsets.US_ASCII);
    static final Pattern ID = Pattern.compile("^[a-z0-9][a-z0-9._-]{0,63}$");
    static final Pattern VERSION = Pattern.compile("^[A-Za-z0-9._-]{1,32}$");
    static final Pattern STARTED_AT = Pattern.compile("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$");
    static final Pattern ABORT = Pattern.compile("^E_[A-Z_]+$");
    public static final Set<String> IOS_STATES =
            Collections.unmodifiableSet(new HashSet<>(Arrays.asList("nominal", "fair", "serious", "critical")));
    public static final Set<String> ANDROID_STATES = Collections.unmodifiableSet(new HashSet<>(
            Arrays.asList("none", "light", "moderate", "severe", "critical", "emergency", "shutdown")));

    /** HMAC-SHA256 under the device key. On Android the key lives in the Keystore and never leaves it. */
    public interface Signer {
        byte[] hmacSha256(byte[] message);
    }

    // ---------------------------------------------------------------- numbers

    /**
     * Python {@code format(x + 0.0, ".Nf")}: correctly rounded, half-to-even on the exact binary value, no locale, and
     * no negative zero once rounded values are normalized by {@link #round}.
     */
    static String fmt(double x, int decimals) {
        BigDecimal r = new BigDecimal(x + 0.0).setScale(decimals, RoundingMode.HALF_EVEN);
        String s = r.toPlainString();
        if (x < 0 && r.signum() == 0) {
            s = "-" + s; // Python keeps the sign of a tiny negative: format(-0.0001, ".3f") == "-0.000"
        }
        return s;
    }

    /** Python {@code float(format(x, ".Nf"))}, with -0.0 normalized to 0.0 (as {@code _num} does before printing). */
    static double round(double x, int decimals) {
        if (!Double.isFinite(x)) {
            throw new IllegalArgumentException("non-finite number");
        }
        double r = Double.parseDouble(fmt(x, decimals));
        return r == 0.0 ? 0.0 : r;
    }

    static String num(Double x, int decimals) {
        return x == null ? "-" : fmt(x + 0.0, decimals);
    }

    private static Double roundOrNull(Double x, int decimals) {
        return x == null ? null : round(x, decimals);
    }

    private static void range(double v, double lo, double hi, String what) {
        if (!(v >= lo && v <= hi)) {
            throw new IllegalArgumentException(what + " out of range");
        }
    }

    // ---------------------------------------------------------------- records

    /** soak_night.v1 meta. */
    public static final class Meta {
        public final String deviceId;
        public final String os; // "android" | "ios"
        public final String osVersion;
        public final int nightIndex;
        public final String modelStep;
        public final double ambientC;
        public final boolean synthetic;
        public final long plannedTokens;
        public final String campaignId;
        public final String startedAt; // yyyy-MM-ddTHH:mm:ssZ (UTC)

        public Meta(String deviceId, String os, String osVersion, int nightIndex, String modelStep, double ambientC,
                boolean synthetic, long plannedTokens, String campaignId, String startedAt) {
            if (!ID.matcher(deviceId).matches() || !ID.matcher(campaignId).matches()) {
                throw new IllegalArgumentException("bad device_id or campaign_id");
            }
            if (!("android".equals(os) || "ios".equals(os))) {
                throw new IllegalArgumentException("bad os");
            }
            if (!VERSION.matcher(osVersion).matches() || !VERSION.matcher(modelStep).matches()) {
                throw new IllegalArgumentException("bad os_version or model_step");
            }
            if (!STARTED_AT.matcher(startedAt).matches()) {
                throw new IllegalArgumentException("bad started_at");
            }
            range(nightIndex, 0, 100_000, "night_index");
            range(plannedTokens, 1, 1_000_000_000, "planned_tokens");
            double a = round(ambientC, 3);
            range(a, -40, 80, "ambient_c");
            this.deviceId = deviceId;
            this.os = os;
            this.osVersion = osVersion;
            this.nightIndex = nightIndex;
            this.modelStep = modelStep;
            this.ambientC = a;
            this.synthetic = synthetic;
            this.plannedTokens = plannedTokens;
            this.campaignId = campaignId;
            this.startedAt = startedAt;
        }

        public String line() {
            return String.join("|", PROTOCOL, deviceId, os, osVersion, Integer.toString(nightIndex), modelStep,
                    num(ambientC, 3), synthetic ? "1" : "0", Long.toString(plannedTokens), campaignId, startedAt);
        }

        Set<String> states() {
            return "ios".equals(os) ? IOS_STATES : ANDROID_STATES;
        }
    }

    /** One sample; describes the interval [t_s(i), t_s(i+1)) (ADR-0015 alignment contract). */
    public static final class Sample {
        public final double tS;
        public final double tokensPerS;
        public final String thermalState;
        public final Double thermalHeadroom;
        public final Double batteryTempC;
        public final double batteryPct;
        public final boolean charging;
        public final double rssMb;
        public final Double duty; // commanded governor duty for the interval; 0 = paused

        public Sample(double tS, double tokensPerS, String thermalState, Double thermalHeadroom, Double batteryTempC,
                double batteryPct, boolean charging, double rssMb, Double duty) {
            this.tS = round(tS, 3);
            this.tokensPerS = round(tokensPerS, 6);
            this.thermalState = thermalState;
            this.thermalHeadroom = roundOrNull(thermalHeadroom, 4);
            this.batteryTempC = roundOrNull(batteryTempC, 3);
            this.batteryPct = round(batteryPct, 3);
            this.charging = charging;
            this.rssMb = round(rssMb, 3);
            this.duty = roundOrNull(duty, 4);
            range(this.tS, 0, 1_000_000, "t_s");
            range(this.tokensPerS, 0, 1_000_000, "tokens_per_s");
            if (this.thermalHeadroom != null) range(this.thermalHeadroom, 0, 100, "thermal_headroom");
            if (this.batteryTempC != null) range(this.batteryTempC, -40, 120, "battery_temp_c");
            range(this.batteryPct, 0, 100, "battery_pct");
            range(this.rssMb, 0, 10_000_000, "rss_mb");
            if (this.duty != null) range(this.duty, 0, 1, "duty");
        }

        public String line() {
            return String.join("|", num(tS, 3), num(tokensPerS, 6), thermalState, num(thermalHeadroom, 4),
                    num(batteryTempC, 3), num(batteryPct, 3), charging ? "1" : "0", num(rssMb, 3), num(duty, 4));
        }
    }

    /** End of night. */
    public static final class Outcome {
        public final boolean completed;
        public final double durationMin;
        public final long tokensTrained;
        public final String abortReason; // null when completed

        public Outcome(boolean completed, double durationMin, long tokensTrained, String abortReason) {
            if (completed != (abortReason == null)) {
                throw new IllegalArgumentException("abort_reason must be null exactly when completed");
            }
            if (abortReason != null && !ABORT.matcher(abortReason).matches()) {
                throw new IllegalArgumentException("bad abort_reason");
            }
            this.completed = completed;
            this.durationMin = round(durationMin, 3);
            range(this.durationMin, 0, 10_000, "duration_min");
            range(tokensTrained, 0, 1_000_000_000, "tokens_trained");
            this.tokensTrained = tokensTrained;
            this.abortReason = abortReason;
        }

        public String line() {
            return String.join("|", completed ? "1" : "0", num(durationMin, 3), Long.toString(tokensTrained),
                    abortReason == null ? "-" : abortReason);
        }
    }

    // ---------------------------------------------------------------- chain

    static byte[] sha256(byte[]... parts) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            for (byte[] p : parts) {
                md.update(p);
            }
            return md.digest();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    static byte[] utf8(String s) {
        return s.getBytes(StandardCharsets.UTF_8);
    }

    static byte[] concat(byte[]... parts) {
        int n = 0;
        for (byte[] p : parts) n += p.length;
        byte[] out = new byte[n];
        int i = 0;
        for (byte[] p : parts) {
            System.arraycopy(p, 0, out, i, p.length);
            i += p.length;
        }
        return out;
    }

    public static String hex(byte[] b) {
        StringBuilder sb = new StringBuilder(b.length * 2);
        for (byte x : b) {
            sb.append(String.format(Locale.ROOT, "%02x", x & 0xff));
        }
        return sb.toString();
    }

    /** Recorder for one night. Not thread-safe; the night loop owns it. */
    public static final class Recorder {
        public final Meta meta;
        public final String keyId;
        private final List<Sample> samples = new ArrayList<>();
        private byte[] head;

        public Recorder(Meta meta, String keyId) {
            if (!ID.matcher(keyId).matches()) {
                throw new IllegalArgumentException("bad key id");
            }
            this.meta = meta;
            this.keyId = keyId;
            this.head = sha256(DOMAIN, utf8(meta.line()));
        }

        public void add(Sample s) {
            if (!meta.states().contains(s.thermalState)) {
                throw new IllegalArgumentException("thermal state not of this OS: " + s.thermalState);
            }
            if (samples.size() >= MAX_SAMPLES) {
                throw new IllegalStateException("too many samples");
            }
            if (!samples.isEmpty() && !(s.tS > samples.get(samples.size() - 1).tS)) {
                throw new IllegalArgumentException("t_s must increase");
            }
            head = sha256(head, utf8(s.line()));
            samples.add(s);
        }

        public List<Sample> samples() {
            return Collections.unmodifiableList(samples);
        }

        public String chainHeadHex() {
            return hex(head);
        }

        public byte[] mac(Outcome o, Signer signer) {
            return signer.hmacSha256(concat(DOMAIN, utf8("mac\u0000"), head, utf8(o.line())));
        }

        /** The signed night as soak_night.v1 JSON (needs at least 2 samples, as the schema does). */
        public String finishJson(Outcome o, Signer signer) {
            if (samples.size() < 2) {
                throw new IllegalStateException("a night needs at least 2 samples");
            }
            String mac = hex(mac(o, signer));
            StringBuilder sb = new StringBuilder(256 + samples.size() * 220);
            sb.append("{\"meta\":{");
            kv(sb, "protocol", str(PROTOCOL)).append(',');
            kv(sb, "device_id", str(meta.deviceId)).append(',');
            kv(sb, "os", str(meta.os)).append(',');
            kv(sb, "os_version", str(meta.osVersion)).append(',');
            kv(sb, "night_index", Integer.toString(meta.nightIndex)).append(',');
            kv(sb, "model_step", str(meta.modelStep)).append(',');
            kv(sb, "ambient_c", fmt(meta.ambientC, 3)).append(',');
            kv(sb, "synthetic", Boolean.toString(meta.synthetic)).append(',');
            kv(sb, "planned_tokens", Long.toString(meta.plannedTokens)).append(',');
            kv(sb, "campaign_id", str(meta.campaignId)).append(',');
            kv(sb, "started_at", str(meta.startedAt));
            sb.append("},\"samples\":[");
            for (int i = 0; i < samples.size(); i++) {
                Sample s = samples.get(i);
                if (i > 0) sb.append(',');
                sb.append('{');
                kv(sb, "t_s", fmt(s.tS, 3)).append(',');
                kv(sb, "tokens_per_s", fmt(s.tokensPerS, 6)).append(',');
                kv(sb, "thermal_state", str(s.thermalState)).append(',');
                kv(sb, "thermal_headroom", s.thermalHeadroom == null ? "null" : fmt(s.thermalHeadroom, 4)).append(',');
                kv(sb, "battery_temp_c", s.batteryTempC == null ? "null" : fmt(s.batteryTempC, 3)).append(',');
                kv(sb, "battery_pct", fmt(s.batteryPct, 3)).append(',');
                kv(sb, "charging", Boolean.toString(s.charging)).append(',');
                kv(sb, "rss_mb", fmt(s.rssMb, 3)).append(',');
                kv(sb, "duty", s.duty == null ? "null" : fmt(s.duty, 4));
                sb.append('}');
            }
            sb.append("],\"outcome\":{");
            kv(sb, "completed", Boolean.toString(o.completed)).append(',');
            kv(sb, "duration_min", fmt(o.durationMin, 3)).append(',');
            kv(sb, "abort_reason", o.abortReason == null ? "null" : str(o.abortReason)).append(',');
            kv(sb, "tokens_trained", Long.toString(o.tokensTrained));
            sb.append("},\"integrity\":{");
            kv(sb, "alg", str(ALG)).append(',');
            kv(sb, "key_id", str(keyId)).append(',');
            kv(sb, "n", Integer.toString(samples.size())).append(',');
            kv(sb, "chain_head", str(chainHeadHex())).append(',');
            kv(sb, "mac", str(mac));
            sb.append("}}");
            return sb.toString();
        }
    }

    /** Device-signed list of a campaign's nights, ordered by night_index 0..n-1 (soak_manifest.v1). */
    public static String manifestJson(String campaignId, String deviceId, List<String> chainHeads, String keyId,
            Signer signer) {
        if (!ID.matcher(campaignId).matches() || !ID.matcher(deviceId).matches() || !ID.matcher(keyId).matches()) {
            throw new IllegalArgumentException("bad id");
        }
        if (chainHeads.isEmpty() || chainHeads.size() > 1000) {
            throw new IllegalArgumentException("need 1..1000 nights");
        }
        List<String> body = new ArrayList<>();
        body.add(campaignId);
        body.add(deviceId);
        body.add(Integer.toString(chainHeads.size()));
        body.addAll(chainHeads);
        String mac = hex(signer.hmacSha256(concat(DOMAIN, utf8("manifest\u0000"), utf8(String.join("|", body)))));
        StringBuilder sb = new StringBuilder("{");
        kv(sb, "alg", str(MANIFEST_ALG)).append(',');
        kv(sb, "campaign_id", str(campaignId)).append(',');
        kv(sb, "device_id", str(deviceId)).append(',');
        kv(sb, "n", Integer.toString(chainHeads.size())).append(',');
        sb.append("\"chain_heads\":[");
        for (int i = 0; i < chainHeads.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(str(chainHeads.get(i)));
        }
        sb.append("],");
        kv(sb, "key_id", str(keyId)).append(',');
        kv(sb, "mac", str(mac));
        return sb.append('}').toString();
    }

    private static StringBuilder kv(StringBuilder sb, String k, String rawValue) {
        return sb.append('"').append(k).append("\":").append(rawValue);
    }

    /** JSON string for the restricted ids and enums used here (validated: no quotes, backslashes or controls). */
    private static String str(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"' || c == '\\' || c < 0x20) {
                throw new IllegalArgumentException("unexpected character in id");
            }
        }
        return '"' + s + '"';
    }
}
