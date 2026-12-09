# run_id=20261209-164a629-a81ca7

[SIMULATION] RC model, iOS governor defaults; parameters are assumptions, not device data.

| heat °C/min | tau min | token share | serious+ min | critical min | peak °C (gov / none) |
|---|---|---|---|---|---|
| 0.3 | 15.0 | 1.0 | 0 | 0 | 30.0 / 30.0 |
| 0.3 | 30.0 | 1.0 | 0 | 0 | 34.0 / 34.0 |
| 0.3 | 60.0 | 0.803 | 0 | 0 | 38.5 / 42.9 |
| 0.8 | 15.0 | 1.0 | 0 | 0 | 37.0 / 37.0 |
| 0.8 | 30.0 | 0.722 | 6.5 | 0 | 42.0 / 49.0 |
| 0.8 | 60.0 | 0.402 | 216.0 | 0 | 42.2 / 72.5 |
| 1.5 | 15.0 | 0.759 | 0 | 0 | 41.9 / 47.5 |
| 1.5 | 30.0 | 0.405 | 209.5 | 0 | 42.3 / 70.0 |
| 1.5 | 60.0 | 0.226 | 163.5 | 2.0 | 46.0 / 114.1 |

[COMPUTED] required sustained train tokens/s in 270 min:

| target@duty | tok/s |
|---|---|
| 50000@duty1.0 | 3.09 |
| 50000@duty0.6 | 5.14 |
| 100000@duty1.0 | 6.17 |
| 100000@duty0.6 | 10.29 |
| 300000@duty1.0 | 18.52 |
| 300000@duty0.6 | 30.86 |

[COMPUTED, formula — not measured] budgets:

| step | train GB s512 | s256 | infer GB 4k | adapter fp16 MB | ckpt MB | base q4 GB |
|---|---|---|---|---|---|---|
| qwen3-4b | 3.63 | 3.38 | 3.22 | 66.1 | 528.5 | 2.26 |
| qwen3-1.7b | 2.02 | 1.81 | 1.79 | 34.9 | 278.9 | 0.97 |
| qwen3-0.6b | 1.13 | 0.95 | 1.16 | 10.1 | 80.7 | 0.34 |