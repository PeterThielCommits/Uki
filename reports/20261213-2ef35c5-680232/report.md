# run_id=20261213-2ef35c5-680232

acc_norm (log-prob per byte of the option), Wilson 95% CI; chance = mean 1/#options of the drawn items.

| model | ent | constitution | dastur | kazmmlu |
|---|---|---|---|---|
| chance | 0.194 | 0.250 | 0.250 | 0.248 |
| Qwen/Qwen3-0.6B | 0.205 [0.155, 0.266] | **0.650** [0.582, 0.713] | **0.775** [0.712, 0.827] | 0.205 [0.155, 0.266] |
| Qwen/Qwen3-0.6B+.cache/kk/run_full/adapter | 0.195 [0.146, 0.255]; Δ -0.010 [-0.060, +0.040] | **0.700** [0.633, 0.759]; Δ +0.050 [+0.005, +0.095] | **0.810** [0.750, 0.858]; Δ +0.035 [+0.000, +0.070] | 0.210 [0.159, 0.272]; Δ +0.005 [-0.045, +0.055] |
| Qwen/Qwen3-0.6B+.cache/kk/run/adapter | 0.175 [0.129, 0.234]; Δ -0.030 [-0.080, +0.020] | **0.695** [0.628, 0.755]; Δ +0.045 [+0.000, +0.090] | **0.825** [0.766, 0.871]; Δ +0.050 [+0.020, +0.085] | 0.225 [0.173, 0.288]; Δ +0.020 [-0.030, +0.070] |
| Qwen/Qwen3-1.7B | 0.210 [0.159, 0.272]; Δ +0.005 [-0.055, +0.070] | **0.720** [0.654, 0.778]; Δ +0.070 [+0.025, +0.120] | **0.800** [0.739, 0.850]; Δ +0.025 [-0.020, +0.070] | 0.245 [0.191, 0.309]; Δ +0.040 [-0.020, +0.100] |

**bold** = lower CI bound above chance. Δ = paired difference vs `Qwen/Qwen3-0.6B` (bootstrap over items).
Items: {'ent': 200, 'constitution': 200, 'dastur': 200, 'kazmmlu': 200}; load: {'ent_raw': 9078, 'ent_unique': 7315, 'constitution': 411, 'dastur': 962, 'kazmmlu_kk_raw': 9492, 'kazmmlu_dropped_as_ent_or_repeat': 2098}; items dropped before drawing as sharing a 6-gram with training files: {'ent': 20, 'constitution': 12, 'dastur': 21, 'kazmmlu': 15}
