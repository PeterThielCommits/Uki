# run_id=20261210-c48a141-7afa1a

[COMPUTED, not measured on devices]

| model | params B | disk q4 GB | infer RAM GB (4k ctx) | train RAM GB (seq 512, r) |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B | 0.596 | 0.335 | 1.16 | 1.13 (r=8) |
| Qwen/Qwen3-1.7B | 1.721 | 0.968 | 1.79 | 2.02 (r=16) |
| Qwen/Qwen3-4B | 4.02 | 2.261 | 3.22 | 3.63 (r=16) |
| microsoft/Phi-4-mini-instruct | 3.84 | 2.16 | 3.05 | 3.54 (r=16) |
| google/gemma-4-E2B-it | 5.104 | 2.871 | 3.37 | 4.17 (r=16) |