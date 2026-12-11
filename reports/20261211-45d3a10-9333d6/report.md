# run_id=20261211-45d3a10-9333d6

[LAB] real-model night, Qwen/Qwen3-0.6B, persona p00, CPU, 40 steps, forced train_local, replay share 0.2.

Phases completed: 10/10, abort: None, decision: rolled_back (scale None, reason E_GUARD_FAILED_GENERAL).

Base: acc_norm ru 0.475, kk 0.175 (n=40 each); JSON validity 0.75; tau_general 2.54 pp, tau_sub 3.00 pp.

| scale | Δ hold-out NLL ± SE | Δ acc ru pp | Δ acc kk pp | probe leaks | JSON validity | adapter valid |
|---|---|---|---|---|---|---|
| 1.0 | -2.907 ± 0.171 | -10.0 | -7.5 | 0 | 1.00 | True |
| 0.75 | -2.748 ± 0.156 | -10.0 | -5.0 | 0 | 1.00 | True |
| 0.5 | -2.382 ± 0.135 | -7.5 | -2.5 | 0 | 1.00 | True |

Counts: {"adapter_promoted": 0, "battery_pct": 80, "guard_rolled_back": 1, "holdout_examples": 24, "import_issues": 0, "pii_api_key": 5, "pii_card": 3, "pii_email": 20, "pii_iban": 5, "pii_iin": 6, "pii_otp": 1, "pii_password": 4, "pii_person": 144, "pii_phone": 15, "plan_tokens_per_night": 2048, "records_dropped_secrets": 0, "records_new": 1451, "replay_examples": 54, "train_examples": 216, "train_target_tokens": 2048, "trained_steps": 40}
Phase minutes: {"CLEANUP": 0.001, "DATASET_DELTA": 0.01, "DECIDE": 0.0, "GUARD": 12.209, "INGEST_DELTA": 0.001, "PLAN": 0.0, "PRECHECK": 0.0, "REPORT": 0.0, "SCRUB": 0.004, "TRAIN": 3.254}