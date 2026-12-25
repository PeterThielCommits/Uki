package online.getuki.core;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Map;
import org.junit.Test;

/**
 * Whole nights on a simulated phone (virtual clock, first-order thermal model): the loop must keep the cadence, obey
 * the governor and the power policy, survive a kill, and write a log the Python verifier accepts. Logs are also
 * written to {@code build/sim-nights/} when {@code uki.simOut} is set, for the cross-language check.
 */
public class NightLoopTest {
    static final byte[] KEY = new byte[32];

    static {
        for (int i = 0; i < 32; i++) KEY[i] = (byte) (0x40 + i);
    }

    /** Simulated phone: compute heats it, sleep lets it cool; thermal states from temperature. */
    static final class SimPhone implements NightLoop.Device, NightLoop.Clock, NightLoop.Compute, NightLoop.Store {
        long nowMs = 1_767_300_000_000L;
        double tempC = 31.0;
        final double ambientC = 24.0;
        final double heatPerS; // °C/s while computing at full power
        final double tau = 600.0; // s, cooling time constant
        final double stepS = 0.5;
        Long unplugAtMs;
        Long killAtMs;
        NightRecord lastSaved;
        long steps;
        long checkpoints;

        SimPhone(double heatPerS) {
            this.heatPerS = heatPerS;
        }

        private void advance(double s, boolean computing) {
            double dt = 1.0;
            for (double done = 0; done < s; done += dt) {
                double d = Math.min(dt, s - done);
                tempC += d * ((computing ? heatPerS : 0.0) - (tempC - ambientC) / tau);
            }
            nowMs += Math.round(s * 1000);
            if (killAtMs != null && nowMs >= killAtMs) {
                killAtMs = null;
                throw new Killed();
            }
        }

        String state() {
            if (tempC < 38) return "none";
            if (tempC < 41) return "light";
            if (tempC < 43) return "moderate";
            if (tempC < 45) return "severe";
            if (tempC < 48) return "critical";
            return "emergency";
        }

        @Override
        public NightLoop.Reading read() {
            boolean charging = unplugAtMs == null || nowMs < unplugAtMs;
            return new NightLoop.Reading(state(), Math.max(0.0, (tempC - 30.0) / 15.0), tempC - 3.0, 80.0, charging,
                    true, false, 20.0, 900.0);
        }

        @Override
        public long nowMs() {
            return nowMs;
        }

        @Override
        public void sleepMs(long ms) {
            advance(ms / 1000.0, false);
        }

        @Override
        public double monotonicS() {
            return nowMs / 1000.0;
        }

        @Override
        public long step() {
            advance(stepS, true);
            steps++;
            return 64;
        }

        @Override
        public void checkpoint() {
            checkpoints++;
        }

        @Override
        public void save(NightRecord r) {
            lastSaved = r.copy();
        }
    }

    static final class Killed extends RuntimeException {
        private static final long serialVersionUID = 1L;
    }

    static NightRecord newNight(SimPhone ph, long plannedTokens, double windowMin, int index) {
        SoakLog.Meta meta = new SoakLog.Meta("sim-android", "android", "15", index, "synthetic-load", 24.0, true,
                plannedTokens, "sim-campaign", "2026-12-25T21:00:00Z");
        GovernorState g = GovernorState.start(GovernorConfig.ANDROID, ph.state(), 0.0, null);
        return new NightRecord(meta, "sim-key", ph.nowMs, windowMin * 60, g);
    }

    static NightLoop loop(SimPhone ph) {
        return new NightLoop(GovernorConfig.ANDROID, new PowerPolicy(), ph, ph, ph, ph, GoldenTest.rawKey(KEY),
                (s, d, t, e) -> { });
    }

    @SuppressWarnings("unchecked")
    static List<Map<String, Object>> samples(String json) {
        return (List<Map<String, Object>>) ((Map<String, Object>) MiniJson.parse(json)).get("samples");
    }

    static void save(String name, String json) throws IOException {
        String dir = System.getProperty("uki.simOut");
        if (dir != null) {
            Path d = Paths.get(dir);
            Files.createDirectories(d);
            Files.write(d.resolve(name), json.getBytes(StandardCharsets.UTF_8));
        }
    }

    /** Cadence, window and governor invariants every log must satisfy. */
    static void invariants(String json) {
        invariants(json, 0);
    }

    /** As above, allowing {@code allowedGaps} restart holes (a killed process leaves one, honestly visible). */
    @SuppressWarnings("unchecked")
    static void invariants(String json, int allowedGaps) {
        Map<String, Object> night = (Map<String, Object>) MiniJson.parse(json);
        Map<String, Object> meta = (Map<String, Object>) night.get("meta");
        List<Map<String, Object>> ss = samples(json);
        double reported = ((Number) ((Map<String, Object>) night.get("outcome")).get("duration_min")).doubleValue();
        double lastT = ((Number) ss.get(ss.size() - 1).get("t_s")).doubleValue();
        double span = (lastT + NightLoop.SAMPLE_S) / 60.0; // how uki.eval.gate2 measures a night
        assertTrue("night longer than its window: " + Math.max(reported, span) + " min (" + meta.get("night_index")
                + ")", Math.max(reported, span) <= 360.0);
        double prev = -1;
        int gaps = 0;
        for (Map<String, Object> s : ss) {
            double t = ((Number) s.get("t_s")).doubleValue();
            if (prev >= 0 && t - prev > 31.5) {
                gaps++;
                assertTrue("gap at " + t, gaps <= allowedGaps);
            }
            prev = t;
            double duty = ((Number) s.get("duty")).doubleValue();
            double allowed = GovernorConfig.ANDROID.dutyOf((String) s.get("thermal_state"));
            assertTrue("duty " + duty + " above " + allowed + " at " + t, duty <= allowed + 1e-9);
            if (duty == 0.0) {
                assertEquals("no compute while paused at " + t, 0.0, ((Number) s.get("tokens_per_s")).doubleValue(),
                        1e-9);
            }
        }
    }

    @Test
    public void fullWindowNightOnAHotPhone() throws Exception {
        SimPhone ph = new SimPhone(0.02); // heats to ~36 °C above ambient at full load: the governor must hold it
        NightRecord r = newNight(ph, 1_000_000_000L, 360, 0);
        NightLoop.Result res = loop(ph).run(r, false);
        assertFalse(res.completed);
        assertEquals(PowerPolicy.E_WINDOW_EXHAUSTED, res.abortReason);
        assertNotNull(res.json);
        assertEquals(359.5, res.minutes, 0.5);
        int n = samples(res.json).size();
        assertTrue("samples " + n, n >= 715 && n <= 722);
        invariants(res.json);
        assertTrue("trained something", res.tokens > 0);
        assertTrue("governor paused or throttled", ph.tempC < 48);
        save("night-sim-hot-000.json", res.json);
    }

    @Test
    public void plannedTokensCompleteTheNight() throws Exception {
        SimPhone ph = new SimPhone(0.005);
        NightRecord r = newNight(ph, 200_000L, 360, 1);
        NightLoop.Result res = loop(ph).run(r, false);
        assertTrue(res.completed);
        assertEquals(null, res.abortReason);
        assertTrue(res.tokens >= 200_000L);
        assertTrue(res.minutes < 360);
        invariants(res.json);
        save("night-sim-cool-001.json", res.json);
    }

    @Test
    public void unpluggingStopsTheNight() throws Exception {
        SimPhone ph = new SimPhone(0.005);
        ph.unplugAtMs = ph.nowMs + 3_600_000L;
        NightLoop.Result res = loop(ph).run(newNight(ph, 1_000_000_000L, 360, 2), false);
        assertFalse(res.completed);
        assertEquals(PowerPolicy.E_NOT_CHARGING, res.abortReason);
        assertEquals(60.0, res.minutes, 1.0);
        invariants(res.json);
        save("night-sim-unplug-002.json", res.json);
    }

    @Test
    public void killedNightContinuesFromItsRecord() throws Exception {
        SimPhone ph = new SimPhone(0.01);
        ph.killAtMs = ph.nowMs + 7_200_000L + 12_345L; // inside an interval, two hours in
        NightRecord r = newNight(ph, 1_000_000_000L, 360, 3);
        try {
            loop(ph).run(r, false);
            throw new AssertionError("expected the simulated kill");
        } catch (Killed k) {
            // the process is gone; only what the store saved survives
        }
        NightRecord saved = ph.lastSaved;
        assertNotNull(saved.pending);
        int before = saved.samples.size();
        ph.nowMs += 90_000L; // the OS restarts the service 90 s later
        NightLoop.Result res = loop(ph).run(saved, true);
        assertEquals(PowerPolicy.E_WINDOW_EXHAUSTED, res.abortReason);
        List<Map<String, Object>> ss = samples(res.json);
        Map<String, Object> lost = ss.get(before);
        assertEquals("the interval the process died in is signed at zero throughput", 0.0,
                ((Number) lost.get("tokens_per_s")).doubleValue(), 0.0);
        double gap = ((Number) ss.get(before + 1).get("t_s")).doubleValue()
                - ((Number) lost.get("t_s")).doubleValue();
        assertTrue("restart gap is visible in the log: " + gap, gap > 100);
        assertEquals(359.5, res.minutes, 0.5);
        invariants(res.json, 1);
        save("night-sim-killed-003.json", res.json);
    }

    @Test
    public void cancelledNightIsStillSigned() throws Exception {
        SimPhone ph = new SimPhone(0.005);
        NightLoop[] self = new NightLoop[1];
        NightLoop l = new NightLoop(GovernorConfig.ANDROID, new PowerPolicy(), ph, ph, ph, ph, GoldenTest.rawKey(KEY),
                (s, d, t, e) -> {
                    if (e > 600) self[0].cancelled = true; // the user taps "stop" ten minutes in
                });
        self[0] = l;
        NightLoop.Result res = l.run(newNight(ph, 1_000_000_000L, 360, 4), false);
        assertFalse(res.completed);
        assertEquals(PowerPolicy.E_CANCELLED_BY_USER, res.abortReason);
        assertNotNull("a stopped night is still signed and counted", res.json);
        assertEquals(10.5, res.minutes, 0.6);
        invariants(res.json);
    }
}
