# run_id=20261213-65c2068-9eb310

Held-out NLL per token (lower is better); gain = base - tuned, paired bootstrap 95% CI over texts.

| set | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---|
| eval_wiki_kk | 2.0645 | 1.9401 | +0.1244 | [+0.1015, +0.1488] |
| eval_web_kk | 4.0738 | 3.3922 | +0.6817 | [+0.6494, +0.7135] |
| eval_abai | 4.8418 | 4.0986 | +0.7432 | [+0.7013, +0.7891] |
| eval_web_ru | 2.8819 | 2.7935 | +0.0884 | [+0.0757, +0.1011] |

Belebele multiple choice (accuracy, option log-likelihood), same items before and after:

| lang | n | base | tuned | gain | 95% CI |
|---|---:|---:|---:|---:|---|
| kk | 200 | 0.365 | 0.330 | -0.035 | [-0.075, +0.005] |
| ru | 200 | 0.565 | 0.550 | -0.015 | [-0.045, +0.015] |

Training: 159 steps, 651264 tokens, 7527.9 s; train loss 4.094 -> 3.341; mix {'train_kk': 494080, 'train_abai': 75776, 'train_ru': 81408, 'ru_used': 81408}
