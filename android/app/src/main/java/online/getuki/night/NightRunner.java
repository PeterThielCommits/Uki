package online.getuki.night;

import android.content.Context;
import android.os.Build;
import android.os.SystemClock;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.TimeZone;
import online.getuki.core.GovernorConfig;
import online.getuki.core.GovernorState;
import online.getuki.core.NightLoop;
import online.getuki.core.NightRecord;
import online.getuki.core.PowerPolicy;
import online.getuki.core.SoakLog;

/**
 * Android side of a night: provision the key, wait (armed) for the charger and a dark screen, then hand the night to
 * the platform-free {@link NightLoop} with Android adapters, and write the signed log where {@code adb pull} finds it.
 */
final class NightRunner implements Runnable {
    static final long ARM_TIMEOUT_MS = 4L * 3600 * 1000;
    static final int MATRIX_N = 384;
    /** A synthetic step is far cheaper than a training step: no token plan may end the night, only its window. */
    static final long SYNTHETIC_PLAN = 1_000_000_000L;

    interface Listener extends NightLoop.Listener {
        void armed();

        void finished(String summary);
    }

    private final Context ctx;
    private final Prefs prefs;
    private final Listener listener;
    private final PowerPolicy policy = new PowerPolicy();
    private final GovernorConfig cfg = GovernorConfig.ANDROID;
    private volatile NightLoop loop;
    private volatile boolean cancelled;

    NightRunner(Context ctx, Listener listener) {
        this.ctx = ctx.getApplicationContext();
        this.prefs = new Prefs(ctx);
        this.listener = listener;
    }

    void cancel() {
        cancelled = true;
        NightLoop l = loop;
        if (l != null) {
            l.cancelled = true;
        }
    }

    void osExpiring() {
        NightLoop l = loop;
        if (l != null) {
            l.osExpiring = true;
        }
    }

    @Override
    public void run() {
        try {
            body();
        } catch (IOException | RuntimeException e) {
            listener.finished("Ошибка ночи: " + e.getMessage());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            listener.finished("Ночь прервана");
        }
    }

    private NightLoop.Reading read() {
        DeviceProbe p = DeviceProbe.read(ctx);
        return new NightLoop.Reading(p.thermalState, p.headroom, p.batteryTempC, p.batteryPct, p.charging,
                !prefs.effectiveRequireScreenOff() || p.screenOff, p.powerSave, p.freeStorageGb, p.rssMb);
    }

    private boolean ready(NightLoop.Reading p) {
        return p.charging && p.userIdle && p.batteryPct >= policy.minBatteryPct && !p.powerSave
                && p.freeStorageGb >= policy.minFreeStorageGb;
    }

    private static String utcNow() {
        SimpleDateFormat f = new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.ROOT);
        f.setTimeZone(TimeZone.getTimeZone("UTC"));
        return f.format(new Date());
    }

    private static String osVersion() {
        String v = Build.VERSION.RELEASE == null ? "unknown" : Build.VERSION.RELEASE;
        v = v.replaceAll("[^A-Za-z0-9._-]", "-");
        return v.isEmpty() ? "unknown" : (v.length() > 32 ? v.substring(0, 32) : v);
    }

    private void body() throws IOException, InterruptedException {
        String keyId = DeviceKeys.importIfPresent(ctx, prefs);
        SyntheticLoadEngine engine = new SyntheticLoadEngine(prefs.threads(), MATRIX_N);
        boolean trial = prefs.trialRun() || keyId == null || !DeviceKeys.present(keyId);
        if (trial) {
            if (!engine.synthetic()) {
                listener.finished("Нет ключа подписи: выполните tools/soak/provision_key.py (см. android/README.md)");
                return;
            }
            keyId = DeviceKeys.ensureTrialKey();
        } else if (!prefs.deviceId().equals(prefs.keyDeviceId())) {
            listener.finished("Ключ выдан для устройства " + prefs.keyDeviceId() + ", а в настройках "
                    + prefs.deviceId() + ": верните ID или выдайте новый ключ");
            return;
        }
        String campaign = trial ? Prefs.TRIAL_CAMPAIGN : prefs.campaignId();
        NightRecord rec = RecordStore.load(ctx);
        boolean resumed = rec != null;
        if (!resumed) {
            Double ambient = prefs.ambientC();
            if (ambient == null) {
                listener.finished("Укажите температуру в комнате перед ночью");
                return;
            }
            long armUntil = System.currentTimeMillis() + ARM_TIMEOUT_MS;
            NightLoop.Reading p = read();
            while (!ready(p)) {
                if (cancelled) {
                    listener.finished("Отменено до начала ночи");
                    return;
                }
                if (System.currentTimeMillis() > armUntil) {
                    listener.finished("За 4 часа не дождались зарядки и выключенного экрана");
                    return;
                }
                listener.armed();
                Thread.sleep(5_000L);
                p = read();
            }
            SoakLog.Meta meta = new SoakLog.Meta(prefs.deviceId(), "android", osVersion(), prefs.nightIndex(campaign),
                    engine.modelStep(), ambient, engine.synthetic(),
                    engine.synthetic() ? SYNTHETIC_PLAN : prefs.plannedTokens(), campaign, utcNow());
            RecordStore.delete(ctx); // a fresh night starts with a fresh engine directory
            rec = new NightRecord(meta, keyId, System.currentTimeMillis(), prefs.effectiveWindowMin() * 60.0,
                    GovernorState.start(cfg, p.thermalState, 0.0, prefs.carriedBudgetS()));
            RecordStore.save(ctx, rec);
        } else {
            prefs.countKillRecovered();
        }
        engine.open(RecordStore.engineDir(ctx));
        try {
            NightLoop l = new NightLoop(cfg, policy, this::read, new NightLoop.Clock() {
                @Override
                public long nowMs() {
                    return System.currentTimeMillis();
                }

                @Override
                public void sleepMs(long ms) throws InterruptedException {
                    Thread.sleep(ms);
                }

                @Override
                public double monotonicS() {
                    return SystemClock.elapsedRealtimeNanos() / 1e9;
                }
            }, engine, new RecordStore(ctx), DeviceKeys.signer(rec.keyId), listener);
            loop = l;
            if (cancelled) {
                l.cancelled = true; // a stop that arrived while the loop was being built
            }
            write(rec, l.run(rec, resumed));
        } finally {
            engine.close();
        }
    }

    private static String reason(String code) {
        switch (code) {
            case PowerPolicy.E_WINDOW_EXHAUSTED: return "отработала всё время";
            case PowerPolicy.E_NOT_CHARGING: return "остановлена: снята зарядка";
            case PowerPolicy.E_USER_ACTIVE: return "остановлена: включили экран";
            case PowerPolicy.E_LOW_BATTERY: return "остановлена: мало заряда или режим энергосбережения";
            case PowerPolicy.E_LOW_STORAGE: return "остановлена: мало места";
            case PowerPolicy.E_CANCELLED_BY_USER: return "остановлена вами";
            case PowerPolicy.E_OS_EXPIRED: return "остановлена системой";
            default: return code;
        }
    }

    private void write(NightRecord rec, NightLoop.Result res) throws IOException {
        String how = res.completed ? "план выполнен" : reason(res.abortReason);
        if (res.json == null) {
            RecordStore.delete(ctx);
            listener.finished("Ночь закончилась слишком рано для журнала (" + how + ")");
            return;
        }
        File dir = ctx.getExternalFilesDir("soak");
        if (dir == null) {
            dir = new File(ctx.getFilesDir(), "soak");
        }
        if (!dir.isDirectory() && !dir.mkdirs()) {
            throw new IOException("cannot create " + dir);
        }
        String name = String.format(Locale.ROOT, "night-%s-%s-%03d.json", rec.meta.campaignId, rec.meta.deviceId,
                rec.meta.nightIndex);
        File tmp = new File(dir, name + ".tmp");
        Files.write(tmp.toPath(), res.json.getBytes(StandardCharsets.UTF_8));
        if (!tmp.renameTo(new File(dir, name))) {
            throw new IOException("log rename failed");
        }
        prefs.nightWritten(rec.meta.campaignId, res.chainHead, res.governor.calibrated ? res.governor.budgetS : null);
        RecordStore.delete(ctx);
        listener.finished(String.format(Locale.ROOT, "Ночь записана: %s · %.0f мин · %s", name, res.minutes, how));
    }
}
