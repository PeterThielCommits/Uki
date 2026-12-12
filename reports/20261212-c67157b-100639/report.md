# run_id=20261212-c67157b-100639

Held-out NLL per token (lower is better); gain = base - tuned, paired bootstrap 95% CI over texts.

| set | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---|
| eval_wiki_kk | 2.4999 | 2.0381 | +0.4618 | [+0.4471, +0.4769] |
| eval_web_kk | 2.6612 | 1.9769 | +0.6843 | [+0.6595, +0.7092] |
| eval_abai | 3.3021 | 2.5654 | +0.7367 | [+0.6961, +0.7776] |
| eval_web_ru | 2.7788 | 2.6247 | +0.1541 | [+0.1428, +0.1656] |

Belebele multiple choice (accuracy, option log-likelihood), same items before and after:

| lang | n | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---:|---|
| kk | 300 | 0.323 | 0.330 | +0.007 | [-0.027, +0.040] |
| ru | 300 | 0.363 | 0.367 | +0.003 | [-0.033, +0.043] |

Training: 282 steps, 1155072 tokens, 3379.2 s; train loss 2.734 -> 2.125; mix {'train_kk': 934656, 'train_abai': 121856, 'train_ru': 102400, 'ru_used': 102400}
