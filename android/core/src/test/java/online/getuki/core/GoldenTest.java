package online.getuki.core;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;
import org.junit.Test;

/**
 * The port must reproduce the Python reference's golden vectors (ADR-0009): floats within 1e-9 relative, everything
 * else exactly. Vectors live in the repository's {@code tests/golden/}; regenerate them only from the reference.
 */
public class GoldenTest {
    private static Path golden(String name) {
        String dir = System.getProperty("uki.golden", "../../tests/golden");
        return Paths.get(dir, name);
    }

    private static Object load(String name) throws IOException {
        return MiniJson.parse(new String(Files.readAllBytes(golden(name)), StandardCharsets.UTF_8));
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> obj(Object o) {
        return (Map<String, Object>) o;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> arr(Object o) {
        return (List<Object>) o;
    }

    private static Double dbl(Object o) {
        if (o == null) return null;
        if (o instanceof String && "nan".equals(o)) return Double.NaN;
        return ((Number) o).doubleValue();
    }

    private static void close(String what, Double want, Double got) {
        if (want == null) {
            assertNull(what, got);
            return;
        }
        assertTrue(what + ": expected " + want + " got null", got != null);
        double tol = 1e-9 * Math.max(1.0, Math.abs(want));
        assertTrue(what + ": expected " + want + " got " + got, Math.abs(want - got) <= tol);
    }

    private static void governor(String file, GovernorConfig cfg) throws IOException {
        List<Object> rows = arr(load(file));
        Map<String, Object> first = obj(rows.get(0));
        GovernorState gs = GovernorState.start(cfg, (String) first.get("reported"), dbl(first.get("t")),
                dbl(first.get("carried_budget_s")));
        int n = 0;
        for (Object r : rows) {
            Map<String, Object> row = obj(r);
            double t = dbl(row.get("t"));
            ThermalGovernor.Result res = ThermalGovernor.observe(cfg, gs, (String) row.get("reported"),
                    dbl(row.get("headroom")), t, dbl(row.get("battery_temp_c")));
            gs = res.state;
            Map<String, Object> exp = obj(row.get("expect"));
            String at = file + " t=" + row.get("t") + " ";
            close(at + "duty", dbl(exp.get("duty")), res.directive.duty);
            assertEquals(at + "save_checkpoint", exp.get("save_checkpoint"), res.directive.saveCheckpoint);
            assertEquals(at + "replan", exp.get("replan"), res.directive.replan);
            assertEquals(at + "held_state", exp.get("held_state"), gs.state);
            assertEquals(at + "paused", exp.get("paused"), gs.paused);
            assertEquals(at + "serious_events", ((Number) exp.get("serious_events")).intValue(), gs.seriousEvents);
            close(at + "budget_s", dbl(exp.get("budget_s")), gs.budget(cfg));
            assertEquals(at + "calibrated", exp.get("calibrated"), gs.calibrated);
            close(at + "warm_used_s", dbl(exp.get("warm_used_s")), gs.warmUsedS);
            assertEquals(at + "battery_paused", exp.get("battery_paused"), gs.batteryPaused);
            n++;
        }
        assertTrue(file + " has rows", n > 0);
    }

    @Test
    public void governorAndroid() throws IOException {
        governor("governor_android.json", GovernorConfig.ANDROID);
        governor("governor_android_battery.json", GovernorConfig.ANDROID);
    }

    @Test
    public void governorIos() throws IOException {
        // iOS presets are ported too: the same core is meant to back a Swift port's cross-checks
        for (String f : new String[] {"governor_ios.json", "governor_ios_budget.json", "governor_ios_cautious.json",
                "governor_ios_blips.json", "governor_ios_carry.json"}) {
            governor(f, GovernorConfig.IOS);
        }
        GovernorConfig.Builder dip = GovernorConfig.IOS.toBuilder();
        dip.maxHotRunS = 300.0;
        dip.cautiousFirstRunS = null;
        governor("governor_ios_dipguard.json", dip.build());
        GovernorConfig.Builder uncapped = GovernorConfig.IOS.toBuilder();
        uncapped.maxHotRunS = 300.0;
        governor("governor_ios_budget_uncapped.json", uncapped.build());
    }

    @Test
    public void powerPolicy() throws IOException {
        for (Object r : arr(load("power_policy.json"))) {
            Map<String, Object> row = obj(r);
            Map<String, Object> p = obj(row.get("policy"));
            Map<String, Object> s = obj(row.get("snapshot"));
            PowerPolicy pol = new PowerPolicy(dbl(p.get("min_battery_pct")), dbl(p.get("min_free_storage_gb")));
            PowerPolicy.Snapshot snap = new PowerPolicy.Snapshot((Boolean) s.get("charging"),
                    (Boolean) s.get("user_idle"), dbl(s.get("battery_pct")), (Boolean) s.get("low_power_mode"),
                    dbl(s.get("free_storage_gb")), (Boolean) s.get("in_window"), (Boolean) s.get("cancelled"),
                    (Boolean) s.get("os_expiring"));
            assertEquals(String.valueOf(s), row.get("expect"), pol.check(snap));
        }
    }

    static SoakLog.Signer rawKey(byte[] key) {
        return message -> {
            try {
                Mac mac = Mac.getInstance("HmacSHA256");
                mac.init(new SecretKeySpec(key, "HmacSHA256"));
                return mac.doFinal(message);
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        };
    }

    static byte[] unhex(String h) {
        byte[] out = new byte[h.length() / 2];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) Integer.parseInt(h.substring(2 * i, 2 * i + 2), 16);
        }
        return out;
    }

    @Test
    public void soakChain() throws IOException {
        Map<String, Object> g = obj(load("soak_chain.json"));
        Map<String, Object> m = obj(g.get("meta"));
        Map<String, Object> exp = obj(g.get("expect"));
        SoakLog.Meta meta = new SoakLog.Meta((String) m.get("device_id"), (String) m.get("os"),
                (String) m.get("os_version"), ((Number) m.get("night_index")).intValue(), (String) m.get("model_step"),
                dbl(m.get("ambient_c")), (Boolean) m.get("synthetic"), ((Number) m.get("planned_tokens")).longValue(),
                (String) m.get("campaign_id"), (String) m.get("started_at"));
        assertEquals(exp.get("meta_line"), meta.line());
        Map<String, Object> integ = obj(exp.get("integrity"));
        SoakLog.Recorder rec = new SoakLog.Recorder(meta, (String) integ.get("key_id"));
        List<String> lines = new ArrayList<>();
        for (Object o : arr(g.get("samples"))) {
            Map<String, Object> s = obj(o);
            SoakLog.Sample sm = new SoakLog.Sample(dbl(s.get("t_s")), dbl(s.get("tokens_per_s")),
                    (String) s.get("thermal_state"), dbl(s.get("thermal_headroom")), dbl(s.get("battery_temp_c")),
                    dbl(s.get("battery_pct")), (Boolean) s.get("charging"), dbl(s.get("rss_mb")), dbl(s.get("duty")));
            rec.add(sm);
            lines.add(sm.line());
        }
        assertEquals(exp.get("sample_lines"), lines);
        Map<String, Object> o = obj(g.get("outcome"));
        SoakLog.Outcome out = new SoakLog.Outcome((Boolean) o.get("completed"), dbl(o.get("duration_min")),
                ((Number) o.get("tokens_trained")).longValue(), (String) o.get("abort_reason"));
        assertEquals(exp.get("outcome_line"), out.line());
        assertEquals(integ.get("chain_head"), rec.chainHeadHex());
        SoakLog.Signer signer = rawKey(unhex((String) g.get("key_hex")));
        assertEquals(integ.get("mac"), SoakLog.hex(rec.mac(out, signer)));
        String json = rec.finishJson(out, signer);
        Map<String, Object> night = obj(MiniJson.parse(json));
        assertEquals(integ.get("chain_head"), obj(night.get("integrity")).get("chain_head"));
        assertEquals(((Number) integ.get("n")).intValue(), arr(night.get("samples")).size());
    }

    @Test
    public void pythonStyleRounding() {
        assertEquals("0.125", SoakLog.fmt(0.125, 3));
        assertEquals("0.12", SoakLog.fmt(0.125, 2)); // exact tie: half to even, like Python
        assertEquals("2.67", SoakLog.fmt(2.675, 2)); // 2.675 is 2.67499999... in binary: Python also gives 2.67
        assertEquals("-0.000", SoakLog.fmt(-0.0001, 3));
        assertEquals("0.000", SoakLog.num(0.0 * -1, 3));
        assertEquals(0.0, SoakLog.round(-0.0001, 3), 0.0);
        assertTrue(Double.doubleToRawLongBits(SoakLog.round(-0.0001, 3)) == 0L);
    }

    @Test
    public void pauseAfterStep() {
        assertEquals(1.0, ThermalGovernor.pauseAfterStep(1.0, 0.5), 1e-12);
        assertEquals(0.0, ThermalGovernor.pauseAfterStep(3.0, 1.0), 1e-12);
    }
}
