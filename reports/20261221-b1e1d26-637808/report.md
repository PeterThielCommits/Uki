# run_id=20261221-b1e1d26-637808

## Context window, tokens [COMPUTED, HYPOTHESIS budget for simulated profiles]

| profile | qwen3-4b fp16 / q8 KV | qwen3-1.7b fp16 / q8 KV | qwen3-0.6b fp16 / q8 KV |
|---|---|---|---|
| sim-d1-iphone-flagship | 3840 / 7936 | 16384 / 32768 | 21760 / 32768 |
| sim-d2-iphone-older | 0 / 0 | 9216 / 18688 | 14848 / 29696 |
| sim-d3-android-flagship | 14592 / 29440 | 30208 / 32768 | 32768 / 32768 |
| sim-d4-android-mid-kz | 0 / 0 | 9216 / 18688 | 14848 / 29696 |
| sim-d5-android-entry-4gb | 0 / 0 | 2304 / 4864 | 7936 / 15872 |

0 = the model does not fit with a usable window. Budget = 0.4 x RAM (no measured process budget in any profile).

## Loop stop on random toy bigram models [MEASURED, toy, not Qwen3]

| loop stop | ended by model | cut as loop | hit the cap | generated ids |
|---|---|---|---|---|
| off | 6 | 0 | 294 | 75377 |
| on | 6 | 294 | 0 | 6749 |

Ids not generated with the stop on: 91.0%. Reference check cost (Python, this CPU): 5.03 µs per call on 256 ids, 1.288 ms per 256-token answer.
