# run_id=20261212-c67157b-e8bca7

Held-out NLL per token (lower is better); gain = base - tuned, paired bootstrap 95% CI over texts.

| set | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---|
| eval_wiki_kk | 2.4999 | 2.0917 | +0.4082 | [+0.3963, +0.4204] |
| eval_web_kk | 2.6612 | 2.0886 | +0.5727 | [+0.5535, +0.5919] |
| eval_abai | 3.3021 | 2.6656 | +0.6365 | [+0.6016, +0.6721] |
| eval_web_ru | 2.7788 | 2.6278 | +0.1510 | [+0.1406, +0.1619] |

Belebele multiple choice (accuracy, option log-likelihood), same items before and after:

| lang | n | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---:|---|
| kk | 300 | 0.323 | 0.327 | +0.003 | [-0.030, +0.037] |
| ru | 300 | 0.363 | 0.360 | -0.003 | [-0.043, +0.037] |

Training: 130 steps, 532480 tokens, 1594.2 s; train loss 2.696 -> 2.252; mix {'train_kk': 934656, 'train_abai': 121856, 'train_ru': 102400, 'ru_used': 102400}
