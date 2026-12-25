package online.getuki.night;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ComponentName;
import android.content.ContentValues;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.MediaStore;
import android.provider.Settings;
import android.text.InputType;
import android.view.View;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.File;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;
import java.util.Locale;
import online.getuki.core.SoakLog;

/** One screen for the tester: settings, readiness checks (key, battery optimization, OEM autostart), start/stop. */
public final class MainActivity extends Activity {
    private Prefs prefs;
    private EditText deviceId;
    private EditText campaign;
    private EditText ambient;
    private EditText threads;
    private EditText window;
    private EditText tokens;
    private CheckBox screenOff;
    private TextView status;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Runnable tick = new Runnable() {
        @Override
        public void run() {
            refresh();
            ui.postDelayed(this, 5000);
        }
    };

    private EditText field(LinearLayout root, String label, String value, int type) {
        TextView l = new TextView(this);
        l.setText(label);
        root.addView(l);
        EditText e = new EditText(this);
        e.setText(value);
        e.setInputType(type);
        root.addView(e);
        return e;
    }

    private Button button(LinearLayout root, String text, View.OnClickListener on) {
        Button b = new Button(this);
        b.setText(text);
        b.setOnClickListener(on);
        root.addView(b);
        return b;
    }

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        prefs = new Prefs(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(root);
        setContentView(scroll);

        status = new TextView(this);
        status.setTextSize(15);
        root.addView(status);

        int text = InputType.TYPE_CLASS_TEXT;
        int number = InputType.TYPE_CLASS_NUMBER;
        Double amb = prefs.ambientC();
        deviceId = field(root, "ID устройства (как в configs/devices)", prefs.deviceId(), text);
        campaign = field(root, "Кампания замеров", prefs.campaignId(), text);
        ambient = field(root, "Температура в комнате, °C (измерьте)", amb == null ? "" : String.valueOf(amb),
                number | InputType.TYPE_NUMBER_FLAG_DECIMAL | InputType.TYPE_NUMBER_FLAG_SIGNED);
        threads = field(root, "Потоков вычислений (1–8)", String.valueOf(prefs.threads()), number);
        window = field(root, "Окно ночи, мин", String.valueOf(prefs.windowMin()), number);
        tokens = field(root, "План токенов за ночь", String.valueOf(prefs.plannedTokens()), number);
        screenOff = new CheckBox(this);
        screenOff.setText("Останавливать ночь, если включён экран (как в эталоне)");
        screenOff.setChecked(prefs.requireScreenOff());
        root.addView(screenOff);

        button(root, "Пробный прогон, 30 минут", v -> startNight(true));
        button(root, "Начать ночь", v -> startNight(false));
        button(root, "Остановить", v -> NightService.stop(this));
        button(root, "Отправить последний журнал", v -> shareLog());
        button(root, "Не ограничивать в фоне (батарея)", v -> askBatteryExemption());
        if (isXiaomi()) {
            button(root, "Xiaomi: разрешить автозапуск", v -> openXiaomiAutostart());
        }
        button(root, "Подписать манифест кампании", v -> signManifest());

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, 1);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        try {
            DeviceKeys.importIfPresent(this, prefs);
        } catch (IOException e) {
            NightService.lastStatus = "Ключ не принят: " + e.getMessage();
        }
        ui.post(tick);
    }

    @Override
    protected void onPause() {
        super.onPause();
        ui.removeCallbacks(tick);
    }

    private static boolean isXiaomi() {
        String m = Build.MANUFACTURER == null ? "" : Build.MANUFACTURER.toLowerCase(Locale.ROOT);
        return m.contains("xiaomi") || m.contains("redmi") || m.contains("poco");
    }

    private boolean ignoringBatteryOptimizations() {
        return getSystemService(PowerManager.class).isIgnoringBatteryOptimizations(getPackageName());
    }

    private void refresh() {
        String keyId = prefs.keyId();
        StringBuilder sb = new StringBuilder();
        sb.append("Ключ подписи: ").append(DeviceKeys.present(keyId) ? keyId + " (для " + prefs.keyDeviceId() + ")"
                : "только пробный (для Гейта 2 нужен ключ лаборатории)").append('\n');
        sb.append("Фоновые ограничения батареи: ").append(ignoringBatteryOptimizations() ? "сняты" : "ВКЛЮЧЕНЫ")
                .append('\n');
        sb.append("Ночь №").append(prefs.nightIndex(prefs.campaignId())).append(" в кампании · восстановлений после убийства: ")
                .append(prefs.killsRecovered()).append('\n');
        if (RecordStore.exists(this)) {
            sb.append("Есть незавершённая ночь: «Начать ночь» продолжит её\n");
        }
        String last = NightService.lastStatus;
        if (last != null && !last.isEmpty()) {
            sb.append("Сейчас: ").append(last).append('\n');
        }
        File log = lastLog();
        sb.append("Последний журнал: ").append(log == null ? "ещё нет" : log.getName());
        status.setText(sb.toString());
    }

    private File lastLog() {
        File dir = getExternalFilesDir("soak");
        File[] logs = dir == null ? null : dir.listFiles((d, n) -> n.startsWith("night-") && n.endsWith(".json"));
        File best = null;
        if (logs != null) {
            for (File f : logs) {
                if (best == null || f.lastModified() > best.lastModified()) {
                    best = f;
                }
            }
        }
        return best;
    }

    /** Copies the newest log to Download/Uki and opens the share sheet. The log holds numbers only, no user text. */
    private void shareLog() {
        File log = lastLog();
        if (log == null) {
            NightService.lastStatus = "Журнала ещё нет: сначала проведите прогон";
            refresh();
            return;
        }
        ContentValues v = new ContentValues();
        v.put(MediaStore.MediaColumns.DISPLAY_NAME, log.getName());
        v.put(MediaStore.MediaColumns.MIME_TYPE, "application/json");
        v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/Uki");
        try {
            Uri uri = getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
            if (uri == null) {
                throw new IOException("нет доступа к загрузкам");
            }
            try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                if (out == null) {
                    throw new IOException("файл не открылся");
                }
                Files.copy(log.toPath(), out);
            }
            Intent send = new Intent(Intent.ACTION_SEND).setType("application/json")
                    .putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            send.setClipData(ClipData.newRawUri(log.getName(), uri));
            startActivity(Intent.createChooser(send, "Отправить журнал"));
        } catch (IOException | RuntimeException e) {
            NightService.lastStatus = "Журнал не отправлен: " + e.getMessage();
            refresh();
        }
    }

    private void startNight(boolean trial) {
        try {
            String amb = ambient.getText().toString().trim().replace(',', '.');
            Double ambientC = amb.isEmpty() ? null : Double.parseDouble(amb);
            int th = Integer.parseInt(threads.getText().toString().trim());
            int win = Integer.parseInt(window.getText().toString().trim());
            long tok = Long.parseLong(tokens.getText().toString().trim());
            if (th < 1 || th > 8 || win < 10 || win > 600 || tok < 1 || (ambientC != null && (ambientC < -40
                    || ambientC > 80))) {
                throw new NumberFormatException();
            }
            if (Prefs.TRIAL_CAMPAIGN.equals(campaign.getText().toString().trim())) {
                NightService.lastStatus = "Имя кампании «trial» занято пробными прогонами";
                refresh();
                return;
            }
            prefs.setTrialRun(trial);
            prefs.save(deviceId.getText().toString().trim(), campaign.getText().toString().trim(), ambientC, th,
                    win, tok, screenOff.isChecked());
        } catch (NumberFormatException e) {
            NightService.lastStatus = "Проверьте числа в настройках";
            refresh();
            return;
        }
        NightService.lastStatus = "Запуск…";
        NightService.start(this);
        refresh();
    }

    private void askBatteryExemption() {
        Intent i = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS)
                .setData(Uri.parse("package:" + getPackageName()));
        try {
            startActivity(i);
        } catch (ActivityNotFoundException e) {
            startActivity(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS));
        }
    }

    /** HyperOS / MIUI keep autostart off by default and kill background work (dontkillmyapp.com/xiaomi). */
    private void openXiaomiAutostart() {
        Intent i = new Intent().setComponent(new ComponentName("com.miui.securitycenter",
                "com.miui.permcenter.autostart.AutoStartManagementActivity"));
        try {
            startActivity(i);
        } catch (ActivityNotFoundException | SecurityException e) {
            startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS)
                    .setData(Uri.parse("package:" + getPackageName())));
        }
    }

    /** End of a campaign: sign the ordered list of its nights so none can be left out of the Gate 2 analysis. */
    private void signManifest() {
        String keyId = prefs.keyId();
        List<String> heads = prefs.chainHeads(prefs.campaignId());
        if (!DeviceKeys.present(keyId) || heads.isEmpty()) {
            NightService.lastStatus = "Нет ключа или ещё нет ночей в кампании";
            refresh();
            return;
        }
        try {
            String json = SoakLog.manifestJson(prefs.campaignId(), prefs.deviceId(), heads, keyId,
                    DeviceKeys.signer(keyId));
            File dir = getExternalFilesDir("soak");
            File out = new File(dir, "manifest-" + prefs.campaignId() + "-" + prefs.deviceId() + ".json");
            Files.write(out.toPath(), json.getBytes(StandardCharsets.UTF_8));
            NightService.lastStatus = "Манифест записан: " + out.getName() + " (" + heads.size() + " ноч.)";
        } catch (IOException | RuntimeException e) {
            NightService.lastStatus = "Манифест не записан: " + e.getMessage();
        }
        refresh();
    }
}
