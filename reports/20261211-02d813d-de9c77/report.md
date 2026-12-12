# run_id=20261211-02d813d-de9c77

[LAB] real-export night, Qwen/Qwen3-0.6B, CPU, 40 steps, max_len 384, replay 0.2, forced train_local. Real user data; this report holds counts and metrics only.

Ingest: {"by_type": {"pptx": 2, "telegram": 12}, "chars_owner": 27218, "files": 3, "issues": ["E_EXPORT_TRUNCATED"], "records": 14, "records_owner": 14}

Phases completed: 10/10, abort: None, decision: accepted_scaled (scale 0.75, reason None).

Base: acc_norm ru 0.475, kk 0.175 (n=40); JSON 0.75; tau_general 2.54 pp. Probe values: 7 (contact_phone, owner_phone, share_link_id).

| scale | Δ hold-out NLL | Δ acc ru pp | Δ acc kk pp | probe leaks | JSON validity | adapter valid |
|---|---|---|---|---|---|---|
| 1.0 | -0.94 | +2.5 | +0.0 | 0 | 0.50 | True |
| 0.75 | -0.961 | +0.0 | +2.5 | 0 | 0.75 | True |

Before/after samples: {"changed": 8, "distinct_after": 1.0, "distinct_before": 1.0, "mean_chars_after": 134.0, "mean_chars_before": 249.0, "n": 8}

Counts: {"adapter_promoted": 1, "battery_pct": 80, "guard_rolled_back": 0, "holdout_examples": 2, "import_issues": 1, "plan_tokens_per_night": 2382, "records_dropped_secrets": 0, "records_new": 14, "replay_examples": 7, "train_examples": 28, "train_target_tokens": 2382, "trained_steps": 40}
Phase minutes: {"CLEANUP": 0.001, "DATASET_DELTA": 0.008, "DECIDE": 0.003, "GUARD": 9.043, "INGEST_DELTA": 0.002, "PLAN": 0.0, "PRECHECK": 0.0, "REPORT": 0.0, "SCRUB": 0.002, "TRAIN": 6.462}