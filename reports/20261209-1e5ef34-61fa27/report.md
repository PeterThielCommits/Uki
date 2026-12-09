# run_id=20261209-1e5ef34-61fa27

[MEASURED, lab CPU proxy — not lab↔phone parity]

| pair | mean KL | p95 KL | top-1 |
|---|---|---|---|
| adapter_effect_fp32_base_vs_tuned | 3.91e-01 | 1.39e+00 | 0.6223 |
| base_fp32_vs_base_q4g64 | 4.69e-01 | 1.90e+00 | 0.6003 |
| tuned_fp32_vs_q4g64_base_plus_fp32_delta | 4.16e-01 | 1.52e+00 | 0.6231 |
| tuned_fp32_vs_bf16 | 2.07e-03 | 6.38e-03 | 0.9648 |
| tuned_fp32_vs_int8_dynamic | 1.40e+00 | 4.46e+00 | 0.3684 |