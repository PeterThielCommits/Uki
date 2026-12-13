# run_id=20261213-d8ec8dc-d5bef7

Held-out NLL per token (lower is better); gain = base - tuned, paired bootstrap 95% CI over texts.

| set | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---|
| eval_wiki_kk | 2.4922 | 2.0338 | +0.4584 | [+0.4451, +0.4721] |
| eval_web_kk | 2.5882 | 1.9355 | +0.6527 | [+0.6295, +0.6759] |
| eval_abai | 3.2432 | 2.5346 | +0.7086 | [+0.6724, +0.7448] |
| eval_web_ru | 2.7788 | 2.6247 | +0.1541 | [+0.1428, +0.1656] |

Belebele multiple choice (accuracy, option log-likelihood), same items before and after:

| lang | n | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---:|---|
| kk | 300 | 0.323 | 0.330 | +0.007 | [-0.027, +0.040] |
| ru | 300 | 0.363 | 0.367 | +0.003 | [-0.033, +0.043] |

Training: 282 steps, 1155072 tokens, 3379.2 s; train loss 2.734 -> 2.125; mix {'train_kk': 934656, 'train_abai': 121856, 'train_ru': 102400, 'ru_used': 102400}
