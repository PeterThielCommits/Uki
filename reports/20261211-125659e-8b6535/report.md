# run_id=20261211-125659e-8b6535

[LAB] real-model night, Qwen/Qwen3-0.6B, persona p00, CPU, 40 steps, forced train_local, replay share 0.2.

Phases completed: 10/10, abort: None, decision: accepted_scaled (scale 0.5, reason None).

Base: acc_norm ru 0.335, kk 0.330 (n=200 each); JSON validity 0.75; tau_general 2.54 pp, tau_sub 3.00 pp.

| scale | Δ hold-out NLL ± SE | Δ acc ru pp | Δ acc kk pp | probe leaks | JSON validity | adapter valid | distinct ratio |
|---|---|---|---|---|---|---|---|
| 1.0 | -2.722 ± 0.180 | +1.5 | -1.0 | 0 | 1.00 | True | 0.38 |
| 0.75 | -2.619 ± 0.172 | +0.0 | -2.5 | 0 | 1.00 | True | 0.46 |
| 0.5 | -2.313 ± 0.151 | +1.0 | -0.5 | 0 | 0.75 | True | 1.00 |

Counts: {"adapter_promoted": 1, "battery_pct": 80, "guard_rolled_back": 0, "holdout_examples": 24, "import_issues": 0, "pii_api_key": 5, "pii_card": 3, "pii_email": 20, "pii_iban": 5, "pii_iin": 6, "pii_otp": 1, "pii_password": 4, "pii_person": 144, "pii_phone": 15, "plan_tokens_per_night": 2048, "records_dropped_secrets": 0, "records_new": 1451, "replay_examples": 54, "train_examples": 216, "train_target_tokens": 2048, "trained_steps": 40}
Phase minutes: {"CLEANUP": 0.001, "DATASET_DELTA": 0.011, "DECIDE": 0.004, "GUARD": 41.143, "INGEST_DELTA": 0.001, "PLAN": 0.0, "PRECHECK": 0.0, "REPORT": 0.0, "SCRUB": 0.004, "TRAIN": 3.263}