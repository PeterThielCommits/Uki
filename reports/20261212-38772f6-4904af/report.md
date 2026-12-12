# run_id=20261212-38772f6-4904af

[LAB] k-fold hold-out on a real export, Qwen/Qwen3-0.6B, CPU, 2 folds, 40 steps/fold, scale 0.5. Real user data; this report holds counts and metrics only.

Examples: 21 style + 3 document in 2 conversations (8 owner messages); the night's own hold-out had 2; here 21 are held out once each, in 2 folds by conversation. Folds: [{'train': 5, 'train_style': 2, 'hold': 19, 'underpowered': True, 'minutes': 3.7}, {'train': 22, 'train_style': 19, 'hold': 2, 'underpowered': False, 'minutes': 5.8}]. A fold trained on fewer than 8 style examples is underpowered: its numbers describe learning from almost nothing, not the night.

NLL by fold (tuned − base): [{'fold': 0, 'n': 19, 'n_train_style': 2, 'mean_delta': 0.48759830416174543}, {'fold': 1, 'n': 2, 'n_train_style': 19, 'mean_delta': -0.6228431463241577}].

NLL (tuned − base, lower is better): mean 0.382 [-0.623, 0.488] over 21 examples / 2 conversations; adapter better on 2, base better on 19.

Style-metric validity (owner reply vs base answer, leave-one-out AUC): 0.77 [0.42, 1.00] (n=8 vs 8); the raw cosine it replaces: 0.72 [0.38, 0.97]. Trusted for this owner: False.

Answers: one per held-out owner message (at most 6 per fold), to the interlocutor's question where the example has one, otherwise to a generic question (a channel post has no question); base and tuned get the same prompt.

Style closeness (−bits/char, higher is closer; 8 answers): base -1.935, tuned -2.110, Δ -0.175 [-0.216, -0.051]; owner's own held-out -2.169; share of the base→owner gap closed n/a. NOT a style claim: the metric failed its validity test.

Same comparison with the raw 3-gram cosine (topic and length included): base 0.201, tuned 0.195, Δ -0.006 [-0.046, 0.007].

Length vs the owner's replies (median ratio): base 0.34, tuned 0.21.

| habit | owner | base | tuned | material | share of gap closed |
|---|---|---|---|---|---|
| latin_share | 0.054 | 0.000 | 0.025 | True | 0.47 |
| digits_per_100ch | 0.551 | 0.368 | 0.296 | True | -0.40 |
| urls_per_1000ch | 0.000 | 0.000 | 0.000 | False | - |
| markdown_bold_per_1000ch | 0.000 | 5.751 | 4.012 | True | 0.30 |
| list_line_share | 0.189 | 0.360 | 0.383 | True | -0.13 |
| newlines_per_100ch | 1.295 | 1.481 | 1.376 | False | - |
| commas_per_100ch | 0.583 | 0.920 | 1.389 | True | -1.39 |
| exclamations_per_100ch | 0.000 | 0.213 | 0.129 | True | 0.39 |
| questions_per_100ch | 0.018 | 0.000 | 0.000 | True | 0.00 |
| emoji_per_100ch | 0.049 | 0.039 | 0.000 | False | - |
| capital_share | 0.033 | 0.023 | 0.032 | True | 0.86 |
| ends_with_period | 0.500 | 0.375 | 0.625 | True | 2.00 |

Answer shape, base: {'capped': 2, 'stopped': 6, 'broken_off': 0, 'looped': 0, 'mean_chars': 504.125, 'mean_chars_stopped': 388.1666666666667}
Answer shape, tuned: {'capped': 1, 'stopped': 7, 'broken_off': 0, 'looped': 0, 'mean_chars': 367.0, 'mean_chars_stopped': 292.42857142857144}