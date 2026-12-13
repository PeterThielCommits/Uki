# run_id=20261213-b033b6b-d1bacb

Held-out NLL per token (lower is better); gain = base - tuned, paired bootstrap 95% CI over texts.

| set | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---|
| eval_wiki_kk | 2.4922 | 3.9018 | -1.4096 | [-1.4434, -1.3769] |
| eval_web_kk | 2.5882 | 4.1120 | -1.5238 | [-1.5836, -1.4640] |
| eval_abai | 3.2432 | 4.7418 | -1.4986 | [-1.5941, -1.4011] |
| eval_web_ru | 2.7788 | 2.8908 | -0.1121 | [-0.1373, -0.0887] |

Belebele multiple choice (accuracy, option log-likelihood), same items before and after:

| lang | n | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---:|---|
| kk | 300 | 0.323 | 0.283 | -0.040 | [-0.087, +0.007] |
| ru | 300 | 0.363 | 0.337 | -0.027 | [-0.073, +0.017] |

Training: 166 steps, 679936 tokens, 2600.0 s; train loss 6.499 -> 4.148; mix {'train_kk': 512768, 'train_abai': 69888, 'train_ru': 99584, 'ru_used': 99584}
