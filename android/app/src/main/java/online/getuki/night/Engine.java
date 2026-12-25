package online.getuki.night;

import java.io.File;
import java.io.IOException;
import online.getuki.core.NightLoop;

/**
 * The compute the night runs. The night loop owns timing, heat and power; the engine only does steps and keeps its
 * own state in {@code dir} so a night killed by the OS continues from the last checkpoint.
 *
 * <p>Implementations: {@link SyntheticLoadEngine} today. Next: the LoRA trainer (llama.cpp / ExecuTorch over JNI,
 * see android/README.md), which reports real trained tokens and returns {@code synthetic() == false}.
 */
interface Engine extends NightLoop.Compute {
    /** Short id written to soak meta.model_step, e.g. "qwen3-0.6b" or "synthetic-load". */
    String modelStep();

    /** True when no model is trained: Gate 2 never counts such nights (meta.synthetic). */
    boolean synthetic();

    /** Restore from {@code dir} if a checkpoint is there; prepare otherwise. */
    void open(File dir) throws IOException;

    /** One compute step; returns the tokens it processed. Called only while the governor allows compute. */
    @Override
    long step() throws IOException;

    /** Persist progress to the directory given to {@link #open}. */
    @Override
    void checkpoint() throws IOException;

    void close();
}
