package online.getuki.night;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;
import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;

/**
 * One reading of everything the night loop needs from the OS. Thermal words are PowerManager.THERMAL_STATUS_* as the
 * governor and soak_night.v1 expect them ("none" … "shutdown").
 */
final class DeviceProbe {
    static final String[] THERMAL = {"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"};
    /** ADPF: the first headroom value decides support; NaN or 0 there = no headroom API on this device. */
    private static Boolean headroomSupported;

    final String thermalState;
    final Double headroom; // null = no API (governor: no penalty); NaN = API cannot say right now (governor: hot)
    final Double batteryTempC; // null = no reading
    final double batteryPct;
    final boolean charging;
    final boolean screenOff;
    final boolean powerSave;
    final double freeStorageGb;
    final double rssMb;

    private DeviceProbe(String thermalState, Double headroom, Double batteryTempC, double batteryPct,
            boolean charging, boolean screenOff, boolean powerSave, double freeStorageGb, double rssMb) {
        this.thermalState = thermalState;
        this.headroom = headroom;
        this.batteryTempC = batteryTempC;
        this.batteryPct = batteryPct;
        this.charging = charging;
        this.screenOff = screenOff;
        this.powerSave = powerSave;
        this.freeStorageGb = freeStorageGb;
        this.rssMb = rssMb;
    }

    /** Call at most once per second (headroom returns NaN when polled faster); the loop reads every 30 s. */
    static DeviceProbe read(Context ctx) {
        PowerManager pm = (PowerManager) ctx.getSystemService(Context.POWER_SERVICE);
        int status = pm.getCurrentThermalStatus();
        String state = status >= 0 && status < THERMAL.length ? THERMAL[status] : "shutdown"; // unknown = hottest
        Double headroom = null;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            float h = pm.getThermalHeadroom(30);
            if (headroomSupported == null) {
                headroomSupported = !(Float.isNaN(h) || h == 0f);
            }
            if (headroomSupported) {
                headroom = Float.isNaN(h) ? Double.NaN : Math.max(0.0, (double) h);
            }
        }
        Intent b = ctx.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        double pct = 0;
        boolean charging = false;
        Double temp = null;
        if (b != null) {
            int level = b.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
            int scale = b.getIntExtra(BatteryManager.EXTRA_SCALE, -1);
            if (level >= 0 && scale > 0) {
                pct = Math.min(100.0, Math.max(0.0, 100.0 * level / scale));
            }
            charging = b.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0;
            int tenths = b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
            if (tenths != Integer.MIN_VALUE) {
                temp = tenths / 10.0;
            }
        }
        double freeGb = ctx.getFilesDir().getUsableSpace() / 1e9;
        return new DeviceProbe(state, headroom, temp, pct, charging, !pm.isInteractive(), pm.isPowerSaveMode(),
                freeGb, rssMb());
    }

    /** Resident set size of this process (the engine runs in-process), from /proc/self/status. */
    static double rssMb() {
        try (BufferedReader r = new BufferedReader(new FileReader("/proc/self/status"))) {
            String line;
            while ((line = r.readLine()) != null) {
                if (line.startsWith("VmRSS:")) {
                    String kb = line.substring(6).trim().split("\\s+")[0];
                    return Long.parseLong(kb) / 1024.0;
                }
            }
        } catch (IOException | NumberFormatException e) {
            // fall through: 0 is a valid "unknown" for the schema, the log stays honest about compute and heat
        }
        return 0.0;
    }
}
