package online.getuki.night;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.ComponentName;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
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

        button(root, "Начать ночь", v -> startNight());
        button(root, "Остановить ночь", v -> NightService.stop(this));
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
                : "НЕТ — см. README").append('\n');
        sb.append("Фоновые ограничения батареи: ").append(ignoringBatteryOptimizations() ? "сняты" : "ВКЛЮЧЕНЫ")
                .append('\n');
        sb.append("Ночь №").append(prefs.nightIndex()).append(" в кампании · восстановлений после убийства: ")
                .append(prefs.killsRecovered()).append('\n');
        if (RecordStore.exists(this)) {
            sb.append("Есть незавершённая ночь: «Начать ночь» продолжит её\n");
        }
        String last = NightService.lastStatus;
        if (last != null && !last.isEmpty()) {
            sb.append("Сейчас: ").append(last).append('\n');
        }
        File dir = getExternalFilesDir("soak");
        sb.append("Журналы: ").append(dir == null ? "—" : dir.getAbsolutePath());
        status.setText(sb.toString());
    }

    private void startNight() {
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
        List<String> heads = prefs.chainHeads();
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
