package online.getuki.night;

import android.content.Context;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.security.keystore.KeyProtection;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.Key;
import java.security.KeyStore;
import java.util.Arrays;
import java.util.regex.Pattern;
import javax.crypto.KeyGenerator;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;
import online.getuki.core.SoakLog;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * The per-device soak-log key (ADR-0015). The lab generates it ({@code tools/soak/provision_key.py}), keeps its copy
 * outside git, and pushes a one-time provisioning file to the phone. The app imports the key into the Android
 * Keystore, where it can sign but never be read back, and deletes the file.
 */
final class DeviceKeys {
    /** Key made on the phone itself: signs trial nights only; the lab has no copy, so it can never pass Gate 2. */
    static final String TRIAL_KEY_ID = "trial-local";
    static final String PROVISION_FILE = "soak-provision.keys.json";
    private static final String STORE = "AndroidKeyStore";
    private static final Pattern ID = Pattern.compile("^[a-z0-9][a-z0-9._-]{0,63}$");
    private static final Pattern HEX = Pattern.compile("^[0-9a-f]{64,256}$");

    private DeviceKeys() {}

    static String alias(String keyId) {
        return "uki-soak-" + keyId;
    }

    /** Where the lab pushes the provisioning file: {@code adb push ... <this dir>/soak-provision.keys.json}. */
    static File provisionFile(Context ctx) {
        File dir = ctx.getExternalFilesDir(null);
        return new File(dir != null ? dir : ctx.getFilesDir(), PROVISION_FILE);
    }

    /**
     * Imports a pushed key if there is one. Returns the key id now in use, or null if none is provisioned. Throws
     * if a provisioning file exists but is invalid (it is deleted either way: a key must not linger in storage).
     */
    static String importIfPresent(Context ctx, Prefs prefs) throws IOException {
        File f = provisionFile(ctx);
        if (!f.exists()) {
            return prefs.keyId();
        }
        byte[] raw = null;
        try {
            JSONObject o = new JSONObject(new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8));
            String keyId = o.getString("key_id");
            String deviceId = o.getString("device_id");
            String hex = o.getString("key");
            if (!ID.matcher(keyId).matches() || !ID.matcher(deviceId).matches() || !HEX.matcher(hex).matches()) {
                throw new IOException("bad provisioning file");
            }
            if (!deviceId.equals(prefs.deviceId())) {
                throw new IOException("key is for device " + deviceId + ", this phone is " + prefs.deviceId());
            }
            raw = unhex(hex);
            KeyStore ks = KeyStore.getInstance(STORE);
            ks.load(null);
            ks.setEntry(alias(keyId), new KeyStore.SecretKeyEntry(new SecretKeySpec(raw, "HmacSHA256")),
                    new KeyProtection.Builder(KeyProperties.PURPOSE_SIGN).build());
            prefs.setKey(keyId, deviceId);
            return keyId;
        } catch (JSONException e) {
            throw new IOException("bad provisioning file", e);
        } catch (java.security.GeneralSecurityException e) {
            throw new IOException("keystore import failed", e);
        } finally {
            if (raw != null) {
                Arrays.fill(raw, (byte) 0);
            }
            if (!f.delete()) {
                f.deleteOnExit();
            }
        }
    }

    static String ensureTrialKey() throws IOException {
        if (!present(TRIAL_KEY_ID)) {
            try {
                KeyGenerator g = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_HMAC_SHA256, STORE);
                g.init(new KeyGenParameterSpec.Builder(alias(TRIAL_KEY_ID), KeyProperties.PURPOSE_SIGN).build());
                g.generateKey();
            } catch (java.security.GeneralSecurityException e) {
                throw new IOException("не удалось создать пробный ключ", e);
            }
        }
        return TRIAL_KEY_ID;
    }

    /** Signer backed by the Keystore key; the key material never enters this process. */
    static SoakLog.Signer signer(String keyId) {
        return message -> {
            try {
                KeyStore ks = KeyStore.getInstance(STORE);
                ks.load(null);
                Key k = ks.getKey(alias(keyId), null);
                if (k == null) {
                    throw new IllegalStateException("soak key " + keyId + " is not in the Keystore");
                }
                Mac mac = Mac.getInstance("HmacSHA256");
                mac.init(k);
                return mac.doFinal(message);
            } catch (java.security.GeneralSecurityException | IOException e) {
                throw new IllegalStateException("signing failed", e);
            }
        };
    }

    static boolean present(String keyId) {
        if (keyId == null) {
            return false;
        }
        try {
            KeyStore ks = KeyStore.getInstance(STORE);
            ks.load(null);
            return ks.containsAlias(alias(keyId));
        } catch (java.security.GeneralSecurityException | IOException e) {
            return false;
        }
    }

    private static byte[] unhex(String h) {
        byte[] out = new byte[h.length() / 2];
        for (int i = 0; i < out.length; i++) {
            out[i] = (byte) Integer.parseInt(h.substring(2 * i, 2 * i + 2), 16);
        }
        return out;
    }
}
