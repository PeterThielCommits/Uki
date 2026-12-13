# run_id=20261213-65c2068-090a1b

acc_norm (log-prob per byte of the option), Wilson 95% CI; chance = mean 1/#options of the drawn items.

| model | ent | constitution | dastur | kazmmlu |
|---|---|---|---|---|
| chance | 0.194 | 0.250 | 0.250 | 0.248 |
| microsoft/Phi-4-mini-instruct | 0.235 [0.182, 0.298] | **0.765** [0.702, 0.818] | **0.795** [0.734, 0.845] | **0.315** [0.255, 0.382] |
| microsoft/Phi-4-mini-instruct+.cache/kk/run_phi4/adapter | **0.270** [0.213, 0.335]; Δ +0.035 [-0.015, +0.085] | **0.755** [0.691, 0.809]; Δ -0.010 [-0.050, +0.030] | **0.775** [0.712, 0.827]; Δ -0.020 [-0.060, +0.020] | 0.285 [0.227, 0.351]; Δ -0.030 [-0.085, +0.025] |

**bold** = lower CI bound above chance. Δ = paired difference vs `microsoft/Phi-4-mini-instruct` (bootstrap over items).
Items: {'ent': 200, 'constitution': 200, 'dastur': 200, 'kazmmlu': 200}; load: {'ent_raw': 9078, 'ent_unique': 7315, 'constitution': 411, 'dastur': 962, 'kazmmlu_kk_raw': 9492, 'kazmmlu_dropped_as_ent_or_repeat': 2098}; items dropped before drawing as sharing a 6-gram with training files: {'ent': 20, 'constitution': 12, 'dastur': 21, 'kazmmlu': 15}
