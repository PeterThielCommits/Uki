# run_id=20261213-2ef35c5-e8ab9d

Tokens per word (lower is better), held-out texts.

| tokenizer | vocab | eval_wiki_kk | eval_web_kk | eval_abai | ent_questions | eval_web_ru | kk/ru |
|---|---:|---:|---:|---:|---:|---:|---:|
| microsoft/Phi-4-mini-instruct | 200029 | 3.10 | 2.54 | 2.79 | 3.23 | 2.02 | 1.26 |
| google/gemma-4-E2B-it | 262144 | 3.71 | 3.39 | 3.48 | 3.79 | 1.99 | 1.70 |
| mistralai/Ministral-3-3B-Instruct-2512 | 131072 | 3.76 | 3.50 | 3.40 | 3.87 | 2.33 | 1.50 |
| Qwen/Qwen3.5-0.8B | 248077 | 4.04 | 3.65 | 3.69 | 4.05 | 1.96 | 1.86 |
| Qwen/Qwen3-0.6B | 151669 | 5.38 | 4.99 | 4.43 | 5.26 | 2.58 | 1.93 |
| HuggingFaceTB/SmolLM3-3B | 128256 | 5.14 | 5.01 | 4.61 | 5.37 | 2.37 | 2.11 |
| ibm-granite/granite-4.2-3b | 100352 | 6.35 | 6.18 | 5.78 | 6.54 | 3.53 | 1.75 |

Qwen3 + K Kazakh BPE tokens (merges appended; trained on train_kk + train_abai only):

| K | vocab | eval_wiki_kk | eval_web_kk | eval_abai | ent_questions | eval_web_ru | kk/ru |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 151669 | 5.38 | 4.99 | 4.43 | 5.26 | 2.58 | 1.93 |
| 1000 | 152669 | 3.87 | 3.27 | 3.11 | 3.84 | 2.57 | 1.27 |
| 4000 | 155669 | 3.55 | 2.89 | 2.77 | 3.44 | 2.54 | 1.14 |
| 8000 | 159669 | 3.40 | 2.74 | 2.62 | 3.26 | 2.51 | 1.09 |
| 16000 | 167669 | 3.28 | 2.63 | 2.47 | 3.10 | 2.47 | 1.06 |

All extended tokenizers round-trip every eval text exactly and keep every special token's id; largest increase on Russian: +0.00% (negative = shorter).
Skipped: none
