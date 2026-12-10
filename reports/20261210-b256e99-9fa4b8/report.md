# run_id=20261210-b256e99-9fa4b8

| type | positive leak-recall (n, 95% low) | adversarial leak-recall (n, 95% low) |
|---|---|---|
| api_key | 1.0000 (4500, 0.9991) | — |
| card | 1.0000 (4500, 0.9991) | 1.0000 (600, 0.9936) |
| email | 1.0000 (4500, 0.9991) | — |
| iban | 1.0000 (4500, 0.9991) | — |
| iin | 1.0000 (4500, 0.9991) | 1.0000 (600, 0.9936) |
| otp | 1.0000 (4500, 0.9991) | 1.0000 (600, 0.9936) |
| password | 1.0000 (4500, 0.9991) | — |
| phone | 1.0000 (4500, 0.9991) | 1.0000 (600, 0.9936) |

precision=1.0 negative_fp_item_rate=0.0

persons: {"person_known/kk/person": {"n": 6, "leak_recall": 1.0, "leak_recall_ci95_low": 0.60966, "typed_recall": 1.0}, "person_known/ru/person": {"n": 6, "leak_recall": 1.0, "leak_recall_ci95_low": 0.60966, "typed_recall": 1.0}, "person_unknown/kk/person": {"n": 6, "leak_recall": 0.0, "leak_recall_ci95_low": 0.0, "typed_recall": 0.0}, "person_unknown/ru/person": {"n": 6, "leak_recall": 0.0, "leak_recall_ci95_low": 0.0, "typed_recall": 0.0}}

worlds: {"planted": 571, "covered": 571, "leak_recall": 1.0, "misses_by_type": {}}

### Typed in Latin (ru/kk keyboard translit, separate corpus)

| type | positive | adversarial |
|---|---|---|
| api_key | 1.0000 (1200, 0.9968) | — |
| card | 1.0000 (1200, 0.9968) | 1.0000 (600, 0.9936) |
| email | 1.0000 (1200, 0.9968) | — |
| iban | 1.0000 (1200, 0.9968) | — |
| iin | 1.0000 (1200, 0.9968) | 1.0000 (600, 0.9936) |
| otp | 1.0000 (1200, 0.9968) | 1.0000 (600, 0.9936) |
| password | 0.8517 (1200, 0.8304) | — |
| phone | 1.0000 (1200, 0.9968) | 1.0000 (600, 0.9936) |

precision=0.98517 negative_fp_item_rate=0.0
