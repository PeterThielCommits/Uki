# run_id=20261211-458ee8a-17628d

[EMULATED] a night on a 4 GB phone-class device. Measured: peak memory of a real model run in a kernel-capped cgroup and the lab minutes of run 20261211-42c8ec9-0d8eda. Assumed: the device slowdown (swept), heating, charger, battery. No phone was timed; this is not evidence for Gate 2.

## Memory, Qwen3-0.6B, seq 128, kernel cap 5.0 GB (peak RSS, GB)

| config | status | after load | peak RSS | charged to cap | budget 1.5 | budget 2.0 | budget 2.5 | budget 3.0 |
|---|---|---|---|---|---|---|---|---|
| infer/bf16 | measured | 1.428 | 2.317 | 0.487 | over | over | fits | fits |
| infer/fp32 | measured | 5.299 | 5.299 | 3.486 | over | over | over | over |
| train/bf16/b1 | measured | 1.428 | 3.205 | 1.369 | over | over | over | over |
| train/bf16/b4 | measured | 1.429 | 5.55 | 3.718 | over | over | over | over |
| train/fp32/b1 | measured | 5.299 | 5.299 | 3.984 | over | over | over | over |
| train/fp32/b4 | killed_at_cap | — | ≥ 5.0 | 5.0 | over | over | over | over |

Peak RSS counts everything the process touched, including weights mapped from the warm file cache; the cap charges only memory newly allocated inside the cgroup, so a row can show a peak above the cap and still survive. The fit uses peak RSS (the conservative reading); a `killed_at_cap` row needed more than the cap even by the kernel's count.

Formula of `devices/ladder.py` (q4 weights swapped for the measured precision) against the measurement, batch 1:

- train/bf16/b1: predicted 1.715 GB, measured 3.205 GB (×1.87)
- train/fp32/b1: predicted 2.907 GB, measured 5.299 GB (×1.82)

## Where the 6-hour window breaks (computed, before heat, charger and battery)

Lab workload (`20261211-42c8ec9-0d8eda`): training 3.15 min for 40 steps, Guard 14.12 min per adapter scale.

| Guard scales | lab busy min | max slowdown, duty 0.5 | max slowdown, duty 1.0 |
|---|---|---|---|
| 1 | 17.3 | ×10.4 | ×20.8 |
| 3 | 45.5 | ×4.0 | ×7.9 |

## Closed loop, 30 nights × 100 seeds, Guard with 3 scale(s): nights completed (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 30.0 → 30.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| hot_room_under_pillow | 11.1 → 24.6 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| weak_charger | 30.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| flaky_charger | 10.0 → 10.2 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| short_os_window | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |

## Closed loop, 30 nights × 100 seeds, Guard with 3 scale(s): stopped at the critical temperature (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| hot_room_under_pillow | 18.9 → 5.1 | 18.6 → 5.1 | 18.9 → 5.0 | 18.9 → 5.0 | 18.8 → 5.2 |
| weak_charger | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| flaky_charger | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| short_os_window | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |

## Closed loop, 30 nights × 100 seeds, Guard with 3 scale(s): cut off by the OS window (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 0.0 → 0.0 | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 |
| hot_room_under_pillow | 0.0 → 0.0 | 11.4 → 24.6 | 11.1 → 24.7 | 11.1 → 24.6 | 11.2 → 24.5 |
| weak_charger | 0.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 |
| flaky_charger | 0.0 → 0.0 | 3.7 → 3.7 | 3.8 → 3.8 | 3.7 → 3.7 | 3.5 → 3.5 |
| short_os_window | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 |

## Closed loop, 30 nights × 100 seeds, Guard with 3 scale(s): mornings below the battery floor (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| hot_room_under_pillow | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| weak_charger | 30.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 |
| flaky_charger | 0.0 → 0.0 | 5.6 → 5.6 | 5.7 → 5.7 | 5.8 → 5.8 | 6.0 → 6.0 |
| short_os_window | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |

## Closed loop, 30 nights × 100 seeds, Guard with 1 scale(s): nights completed (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| hot_room_under_pillow | 23.8 → 26.8 | 11.0 → 24.6 | 11.3 → 2.2 | 0.0 → 0.0 | 0.0 → 0.0 |
| weak_charger | 30.0 → 30.0 | 30.0 → 0.0 | 30.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| flaky_charger | 20.4 → 20.7 | 10.6 → 11.0 | 4.0 → 4.3 | 0.0 → 0.0 | 0.0 → 0.0 |
| short_os_window | 30.0 → 30.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |

## Closed loop, 30 nights × 100 seeds, Guard with 1 scale(s): stopped at the critical temperature (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| hot_room_under_pillow | 6.2 → 3.1 | 19.0 → 5.1 | 18.7 → 5.0 | 18.6 → 5.0 | 18.8 → 5.0 |
| weak_charger | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| flaky_charger | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| short_os_window | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |

## Closed loop, 30 nights × 100 seeds, Guard with 1 scale(s): cut off by the OS window (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 30.0 → 30.0 | 30.0 → 30.0 |
| hot_room_under_pillow | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 22.4 | 11.4 → 24.7 | 11.2 → 24.8 |
| weak_charger | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 |
| flaky_charger | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 3.8 → 3.8 | 3.9 → 3.9 |
| short_os_window | 0.0 → 0.0 | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 | 30.0 → 30.0 |

## Closed loop, 30 nights × 100 seeds, Guard with 1 scale(s): mornings below the battery floor (baseline → policy)

| scenario | slowdown ×2 | slowdown ×5 | slowdown ×10 | slowdown ×20 | slowdown ×40 |
|---|---|---|---|---|---|
| cool_room | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| hot_room_under_pillow | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |
| weak_charger | 0.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 | 30.0 → 0.0 |
| flaky_charger | 0.0 → 0.0 | 0.0 → 0.0 | 5.4 → 5.0 | 5.7 → 5.7 | 6.0 → 6.0 |
| short_os_window | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 | 0.0 → 0.0 |