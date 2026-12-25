package online.getuki.night;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

/**
 * Foreground service that hosts one night. START_STICKY: if the OS kills the process, Android restarts the service
 * and the runner continues from the persisted state (the lost interval is signed with zero throughput).
 */
public final class NightService extends Service implements NightRunner.Listener {
    static final String ACTION_START = "online.getuki.night.START";
    static final String ACTION_STOP = "online.getuki.night.STOP";
    static final String CHANNEL = "night";
    static final int NOTIF_ID = 1;
    static volatile String lastStatus = "";

    private NightRunner runner;
    private Thread thread;
    private PowerManager.WakeLock wakeLock;

    static void start(Context ctx) {
        ctx.startForegroundService(new Intent(ctx, NightService.class).setAction(ACTION_START));
    }

    static void stop(Context ctx) {
        ctx.startService(new Intent(ctx, NightService.class).setAction(ACTION_STOP));
    }

    @Override
    public void onCreate() {
        super.onCreate();
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel(CHANNEL, getString(R.string.channel_name),
                NotificationManager.IMPORTANCE_LOW));
    }

    private Notification notification(String text) {
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class),
                PendingIntent.FLAG_IMMUTABLE);
        PendingIntent stop = PendingIntent.getService(this, 1,
                new Intent(this, NightService.class).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_menu_recent_history)
                .setContentTitle(getString(R.string.app_name))
                .setContentText(text)
                .setContentIntent(open)
                .setOngoing(true)
                .addAction(new Notification.Action.Builder(null, getString(R.string.notif_stop), stop).build())
                .build();
    }

    private void foreground(String text) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTIF_ID, notification(text), ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        } else {
            startForeground(NOTIF_ID, notification(text));
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? ACTION_START : intent.getAction(); // null intent = restart after a kill
        if (ACTION_STOP.equals(action)) {
            if (runner != null && thread != null && thread.isAlive()) {
                runner.cancel();
            } else {
                stopSelf();
            }
            return START_NOT_STICKY;
        }
        foreground(getString(R.string.notif_armed));
        if (thread == null || !thread.isAlive()) {
            PowerManager pm = getSystemService(PowerManager.class);
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "uki:night");
            wakeLock.acquire(11L * 3600 * 1000); // arm window (4 h) + night window (≤ 7 h); released at the end
            runner = new NightRunner(this, this);
            thread = new Thread(runner, "uki-night");
            thread.start();
        }
        return START_STICKY;
    }

    /** Android 15+: a time-limited FGS type ran out. specialUse has no limit, but stop cleanly if one ever applies. */
    @Override
    public void onTimeout(int startId, int fgsType) {
        if (runner != null) {
            runner.osExpiring();
        }
    }

    @Override
    public void armed() {
        lastStatus = getString(R.string.notif_armed);
        getSystemService(NotificationManager.class).notify(NOTIF_ID, notification(lastStatus));
    }

    @Override
    public void running(String thermalState, double duty, long tokens, double elapsedS) {
        lastStatus = String.format(java.util.Locale.ROOT, "%.0f мин · %s · нагрузка %d%% · %d ток.", elapsedS / 60,
                thermalState, Math.round(duty * 100), tokens);
        getSystemService(NotificationManager.class).notify(NOTIF_ID,
                notification(getString(R.string.notif_running, thermalState, Math.round(duty * 100))));
    }

    @Override
    public void finished(String summary) {
        lastStatus = summary;
        if (wakeLock != null && wakeLock.isHeld()) {
            wakeLock.release();
        }
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
