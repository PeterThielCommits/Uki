package online.getuki.night;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Sustained CPU load shaped like a training step: dense float matrix products on {@code threads} worker threads.
 * It trains nothing. It exists to measure, before the real trainer is ported, what Gate 2 cares about on a real
 * phone: how fast it heats, how the governor holds it, how often the OS kills the process, and whether a night
 * survives 6 hours on the charger. "Tokens" here are a fixed nominal count per step (256, one seq-256 sample) so the
 * log keeps its shape; nights are marked synthetic and the Gate 2 analyzer never counts them.
 */
final class SyntheticLoadEngine implements Engine {
    static final long TOKENS_PER_STEP = 256;
    private final int threads;
    private final int n; // matrix side; ~2 n^3 flops per thread per step
    private ExecutorService pool;
    private float[][] a;
    private float[][] b;
    private float[][] c;
    private File dir;
    private long steps;
    private volatile float sink;

    SyntheticLoadEngine(int threads, int n) {
        if (threads < 1 || threads > 16 || n < 32 || n > 1024) {
            throw new IllegalArgumentException("threads 1..16, n 32..1024");
        }
        this.threads = threads;
        this.n = n;
    }

    @Override
    public String modelStep() {
        return "synthetic-load";
    }

    @Override
    public boolean synthetic() {
        return true;
    }

    @Override
    public void open(File dir) throws IOException {
        this.dir = dir;
        if (!dir.isDirectory() && !dir.mkdirs()) {
            throw new IOException("cannot create " + dir);
        }
        File f = new File(dir, "steps.txt");
        steps = f.exists() ? Long.parseLong(new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8).trim()) : 0;
        pool = Executors.newFixedThreadPool(threads);
        a = new float[threads][n * n];
        b = new float[threads][n * n];
        c = new float[threads][n * n];
        for (int t = 0; t < threads; t++) {
            for (int i = 0; i < n * n; i++) {
                a[t][i] = (float) Math.sin(i + t);
                b[t][i] = (float) Math.cos(i - t);
            }
        }
    }

    @Override
    public long step() throws IOException {
        List<Future<?>> fs = new ArrayList<>();
        for (int t = 0; t < threads; t++) {
            final int k = t;
            fs.add(pool.submit(() -> matmul(a[k], b[k], c[k])));
        }
        try {
            for (Future<?> f : fs) {
                f.get();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("interrupted", e);
        } catch (java.util.concurrent.ExecutionException e) {
            throw new IOException("step failed", e);
        }
        steps++;
        return TOKENS_PER_STEP;
    }

    private void matmul(float[] x, float[] y, float[] out) {
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                float v = x[i * n + k];
                int yo = k * n;
                int oo = i * n;
                for (int j = 0; j < n; j++) {
                    out[oo + j] += v * y[yo + j];
                }
            }
        }
        sink += out[(int) (steps % (n * n))]; // keep the JIT from removing the work
        java.util.Arrays.fill(out, 0f);
    }

    @Override
    public void checkpoint() throws IOException {
        File tmp = new File(dir, "steps.txt.tmp");
        Files.write(tmp.toPath(), Long.toString(steps).getBytes(StandardCharsets.UTF_8));
        if (!tmp.renameTo(new File(dir, "steps.txt"))) {
            throw new IOException("checkpoint rename failed");
        }
    }

    @Override
    public void close() {
        if (pool != null) {
            pool.shutdownNow();
        }
    }
}
