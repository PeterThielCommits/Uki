package online.getuki.night;

import android.content.Context;
import android.content.SharedPreferences;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Night settings and the campaign's signed chain heads (SharedPreferences, app-private). */
final class Prefs {
    private static final String FILE = "uki_night";
    static final int TRIAL_WINDOW_MIN = 30;
    /** Nights signed with the phone's own key live in their own campaign, so they never enter a signed manifest. */
    static final String TRIAL_CAMPAIGN = "trial";
    private final SharedPreferences sp;

    Prefs(Context ctx) {
        sp = ctx.getSharedPreferences(FILE, Context.MODE_PRIVATE);
    }

    String deviceId() { return sp.getString("device_id", "d4-android-mid-kz"); }
    String campaignId() { return sp.getString("campaign_id", "s0-pilot"); }
    /** Room temperature in °C, measured by the tester; null until entered (a night does not start without it). */
    Double ambientC() {
        return sp.contains("ambient_c") ? (double) sp.getFloat("ambient_c", 0f) : null;
    }
    int threads() { return sp.getInt("threads", 4); }
    int windowMin() { return sp.getInt("window_min", 360); }
    long plannedTokens() { return sp.getLong("planned_tokens", 100_000L); }
    boolean requireScreenOff() { return sp.getBoolean("require_screen_off", true); }
    /** The 30-minute supervised trial: own window, the screen may stay on, always the local trial key. */
    boolean trialRun() { return sp.getBoolean("trial_run", false); }
    int effectiveWindowMin() { return trialRun() ? TRIAL_WINDOW_MIN : windowMin(); }
    boolean effectiveRequireScreenOff() { return !trialRun() && requireScreenOff(); }
    void setTrialRun(boolean on) { sp.edit().putBoolean("trial_run", on).apply(); }
    /** Index of the next night in this campaign: the manifest fixes nights 0..n-1 per (campaign, device). */
    int nightIndex(String campaign) { return sp.getInt("night_index_" + campaign, 0); }
    String keyId() { return sp.getString("key_id", null); }
    /** The device the provisioned key was issued for: the lab verifies a night only with its own device's key. */
    String keyDeviceId() { return sp.getString("key_device_id", null); }
    int killsRecovered() { return sp.getInt("kills_recovered", 0); }
    /** Calibrated hot-run budget of the previous night (ADR-0014 carry-over), null if none. */
    Double carriedBudgetS() {
        return sp.contains("carried_budget_s") ? (double) sp.getFloat("carried_budget_s", 0f) : null;
    }

    List<String> chainHeads(String campaign) {
        String s = sp.getString("chain_heads_" + campaign, "");
        return s.isEmpty() ? new ArrayList<>() : new ArrayList<>(Arrays.asList(s.split(",")));
    }

    void save(String deviceId, String campaignId, Double ambientC, int threads, int windowMin, long plannedTokens,
            boolean requireScreenOff) {
        SharedPreferences.Editor e = sp.edit()
                .putString("device_id", deviceId)
                .putString("campaign_id", campaignId)
                .putInt("threads", threads)
                .putInt("window_min", windowMin)
                .putLong("planned_tokens", plannedTokens)
                .putBoolean("require_screen_off", requireScreenOff);
        if (ambientC == null) {
            e.remove("ambient_c");
        } else {
            e.putFloat("ambient_c", ambientC.floatValue());
        }
        e.apply();
    }

    void setKey(String keyId, String deviceId) {
        sp.edit().putString("key_id", keyId).putString("key_device_id", deviceId).apply();
    }

    void countKillRecovered() { sp.edit().putInt("kills_recovered", killsRecovered() + 1).apply(); }

    /** A night was written: remember its chain head for the campaign manifest and move to the next index. */
    void nightWritten(String campaign, String chainHead, Double calibratedBudgetS) {
        List<String> heads = chainHeads(campaign);
        heads.add(chainHead);
        SharedPreferences.Editor e = sp.edit()
                .putString("chain_heads_" + campaign, String.join(",", heads))
                .putInt("night_index_" + campaign, nightIndex(campaign) + 1);
        if (calibratedBudgetS != null) {
            e.putFloat("carried_budget_s", calibratedBudgetS.floatValue());
        }
        e.apply();
    }
}
