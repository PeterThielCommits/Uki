package online.getuki.night;

import android.content.Context;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import online.getuki.core.GovernorState;
import online.getuki.core.NightLoop;
import online.getuki.core.NightRecord;
import online.getuki.core.HotRun;
import online.getuki.core.SoakLog;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * Persists the {@link NightRecord} as JSON in app-private storage, atomically after every sample, so a night killed
 * by the OS continues from where it was (NightLoop.Store).
 */
final class RecordStore implements NightLoop.Store {
    private final Context ctx;

    RecordStore(Context ctx) {
        this.ctx = ctx.getApplicationContext();
    }

    @Override
    public void save(NightRecord r) throws IOException {
        save(ctx, r);
    }

    static File dir(Context ctx) {
        return new File(ctx.getFilesDir(), "night");
    }

    static File engineDir(Context ctx) {
        return new File(dir(ctx), "engine");
    }

    private static File file(Context ctx) {
        return new File(dir(ctx), "state.json");
    }

    static boolean exists(Context ctx) {
        return file(ctx).exists();
    }

    static void delete(Context ctx) {
        File d = dir(ctx);
        deleteTree(d);
    }

    private static void deleteTree(File f) {
        File[] kids = f.listFiles();
        if (kids != null) {
            for (File k : kids) {
                deleteTree(k);
            }
        }
        if (f.exists() && !f.delete()) {
            f.deleteOnExit();
        }
    }

    // ------------------------------------------------------------------ JSON

    private static Object num(Double d) {
        if (d == null) return JSONObject.NULL;
        if (d.isNaN()) return "nan";
        return d;
    }

    private static Double dbl(JSONObject o, String k) throws JSONException {
        if (o.isNull(k)) return null;
        Object v = o.get(k);
        if ("nan".equals(v)) return Double.NaN;
        return o.getDouble(k);
    }

    private static String strOrNull(JSONObject o, String k) throws JSONException {
        return o.isNull(k) ? null : o.getString(k);
    }

    static void save(Context ctx, NightRecord r) throws IOException {
        try {
            JSONObject o = new JSONObject();
            JSONObject m = new JSONObject();
            SoakLog.Meta meta = r.meta;
            m.put("device_id", meta.deviceId).put("os", meta.os).put("os_version", meta.osVersion)
                    .put("night_index", meta.nightIndex).put("model_step", meta.modelStep)
                    .put("ambient_c", meta.ambientC).put("synthetic", meta.synthetic)
                    .put("planned_tokens", meta.plannedTokens).put("campaign_id", meta.campaignId)
                    .put("started_at", meta.startedAt);
            o.put("meta", m).put("key_id", r.keyId).put("started_epoch_ms", r.startedEpochMs)
                    .put("window_s", r.windowS).put("tokens", r.tokens);
            JSONArray ss = new JSONArray();
            for (SoakLog.Sample s : r.samples) {
                ss.put(new JSONObject().put("t", s.tS).put("tps", s.tokensPerS).put("state", s.thermalState)
                        .put("head", num(s.thermalHeadroom)).put("temp", num(s.batteryTempC))
                        .put("pct", s.batteryPct).put("chg", s.charging).put("rss", s.rssMb).put("duty", num(s.duty)));
            }
            o.put("samples", ss);
            NightRecord.Pending pending = r.pending;
            if (pending != null) {
                o.put("pending", new JSONObject().put("t", pending.t).put("state", pending.thermalState)
                        .put("head", num(pending.headroom)).put("temp", num(pending.batteryTempC))
                        .put("pct", pending.batteryPct).put("chg", pending.charging).put("rss", pending.rssMb)
                        .put("duty", pending.duty).put("tok0", pending.tokensAtStart));
            }
            o.put("governor", governorJson(r.governor));
            File d = dir(ctx);
            if (!d.isDirectory() && !d.mkdirs()) {
                throw new IOException("cannot create " + d);
            }
            File tmp = new File(d, "state.json.tmp");
            Files.write(tmp.toPath(), o.toString().getBytes(StandardCharsets.UTF_8));
            if (!tmp.renameTo(file(ctx))) {
                throw new IOException("state rename failed");
            }
        } catch (JSONException e) {
            throw new IOException("state encode failed", e);
        }
    }

    static NightRecord load(Context ctx) throws IOException {
        File f = file(ctx);
        if (!f.exists()) {
            return null;
        }
        try {
            JSONObject o = new JSONObject(new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8));
            JSONObject m = o.getJSONObject("meta");
            SoakLog.Meta meta = new SoakLog.Meta(m.getString("device_id"), m.getString("os"),
                    m.getString("os_version"), m.getInt("night_index"), m.getString("model_step"),
                    m.getDouble("ambient_c"), m.getBoolean("synthetic"), m.getLong("planned_tokens"),
                    m.getString("campaign_id"), m.getString("started_at"));
            NightRecord st = new NightRecord(meta, o.getString("key_id"), o.getLong("started_epoch_ms"),
                    o.getDouble("window_s"), governorFrom(o.getJSONObject("governor")));
            st.tokens = o.getLong("tokens");
            JSONArray ss = o.getJSONArray("samples");
            for (int i = 0; i < ss.length(); i++) {
                JSONObject s = ss.getJSONObject(i);
                st.samples.add(new SoakLog.Sample(s.getDouble("t"), s.getDouble("tps"), s.getString("state"),
                        dbl(s, "head"), dbl(s, "temp"), s.getDouble("pct"), s.getBoolean("chg"), s.getDouble("rss"),
                        dbl(s, "duty")));
            }
            if (o.has("pending")) {
                JSONObject p = o.getJSONObject("pending");
                st.pending = new NightRecord.Pending(p.getDouble("t"), p.getString("state"), dbl(p, "head"),
                        dbl(p, "temp"), p.getDouble("pct"), p.getBoolean("chg"), p.getDouble("rss"),
                        p.getDouble("duty"), p.getLong("tok0"));
            }
            return st;
        } catch (JSONException | IllegalArgumentException e) {
            throw new IOException("night state is corrupt", e);
        }
    }

    static JSONObject governorJson(GovernorState g) throws JSONException {
        return new JSONObject().put("state", g.state).put("since", g.sinceS).put("paused", g.paused)
                .put("cool_since", num(g.coolSinceS)).put("serious", g.seriousEvents)
                .put("cooling_since", num(g.coolingSinceS))
                .put("cooling_level", g.coolingLevel == null ? JSONObject.NULL : g.coolingLevel)
                .put("run_start", num(g.hot.runStartS)).put("run_cool_since", num(g.hot.coolSinceS))
                .put("budget", num(g.budgetS)).put("budget_paused_at", num(g.budgetPausedAtS))
                .put("calibrated", g.calibrated).put("warm_used", g.warmUsedS).put("last_obs", num(g.lastObsS))
                .put("battery_paused", g.batteryPaused).put("battery_cool_since", num(g.batteryCoolSinceS))
                .put("budget_pause", g.budgetPause);
    }

    static GovernorState governorFrom(JSONObject o) throws JSONException {
        GovernorState.Editor e = new GovernorState.Editor();
        e.state = o.getString("state");
        e.sinceS = o.getDouble("since");
        e.paused = o.getBoolean("paused");
        e.coolSinceS = dbl(o, "cool_since");
        e.seriousEvents = o.getInt("serious");
        e.coolingSinceS = dbl(o, "cooling_since");
        e.coolingLevel = strOrNull(o, "cooling_level");
        e.hot = new HotRun(dbl(o, "run_start"), dbl(o, "run_cool_since"));
        e.budgetS = dbl(o, "budget");
        e.budgetPausedAtS = dbl(o, "budget_paused_at");
        e.calibrated = o.getBoolean("calibrated");
        e.warmUsedS = o.getDouble("warm_used");
        e.lastObsS = dbl(o, "last_obs");
        e.batteryPaused = o.getBoolean("battery_paused");
        e.batteryCoolSinceS = dbl(o, "battery_cool_since");
        e.budgetPause = o.getBoolean("budget_pause");
        return e.done();
    }
}
