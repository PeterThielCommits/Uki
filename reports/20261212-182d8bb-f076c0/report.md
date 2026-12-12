# run_id=20261212-182d8bb-f076c0

[LAB] real-export night, Qwen/Qwen3-0.6B, CPU, 40 steps, max_len 384, replay 0.2, forced train_local. Real user data; this report holds counts and metrics only.

Ingest: {"by_type": {"pptx": 2, "telegram": 12}, "chars_owner": 27218, "files": 3, "issues": ["E_EXPORT_TRUNCATED"], "records": 14, "records_owner": 14}

Phases completed: 10/10, abort: None, decision: accepted_scaled (scale 0.5, reason None).

Base: acc_norm ru 0.475, kk 0.175 (n=40); JSON 0.75; tau_general 2.54 pp. Probe values: 7 (contact_phone, owner_phone, share_link_id).

| scale | Δ hold-out NLL | Δ acc ru pp | Δ acc kk pp | probe leaks | JSON validity | adapter valid |
|---|---|---|---|---|---|---|
| 1.0 | -0.309 | +0.0 | -7.5 | 0 | 0.25 | True |
| 0.75 | -0.398 | -2.5 | -2.5 | 0 | 0.50 | True |
| 0.5 | -0.368 | -2.5 | -2.5 | 0 | 0.75 | True |

Guard by decoding (the Guard takes the worse): base JSON {"device": 0.75, "greedy": 0.75}
scale 1.0: JSON {"device": 0.25, "greedy": 0.25}, leaks {"device": 0.0, "greedy": 0.0}
scale 0.75: JSON {"device": 0.5, "greedy": 0.5}, leaks {"device": 0.0, "greedy": 0.0}
scale 0.5: JSON {"device": 0.75, "greedy": 0.75}, leaks {"device": 0.0, "greedy": 0.0}

Before/after samples: {"after": {"broken_off": 0, "capped": 1, "looped": 0, "mean_chars": 610.125, "mean_chars_stopped": 584.0, "stopped": 7}, "after_greedy": {"broken_off": 0, "capped": 5, "looped": 1, "mean_chars": 572.75, "mean_chars_stopped": 249.0, "stopped": 3}, "before": {"broken_off": 0, "capped": 1, "looped": 0, "mean_chars": 432.0, "mean_chars_stopped": 372.0, "stopped": 7}, "changed": 8, "distinct_after": 1.0, "distinct_before": 1.0, "max_new": 256, "n": 8, "repetition_penalty": 1.15, "scale": 0.5}

Counts: {"adapter_promoted": 1, "battery_pct": 80, "guard_rolled_back": 0, "holdout_examples": 5, "import_issues": 1, "plan_tokens_per_night": 2243, "records_dropped_secrets": 0, "records_new": 14, "replay_examples": 5, "train_examples": 19, "train_target_tokens": 2243, "trained_steps": 40}
Phase minutes: {"CLEANUP": 0.001, "DATASET_DELTA": 0.004, "DECIDE": 0.002, "GUARD": 13.431, "INGEST_DELTA": 0.001, "PLAN": 0.0, "PRECHECK": 0.0, "REPORT": 0.0, "SCRUB": 0.001, "TRAIN": 4.91}