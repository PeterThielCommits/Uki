# run_id=20261209-af12cda-1b2e5f

[SIMULATION] synthetic signed logs, shipped criteria (status: proposal => never PASS). Not device data.

### governor: budget (ADR-0014), carried across nights — gate FAIL, total 1858.0 night-min

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 37 / 38 / 40 | 0.5 |
| d2-iphone-older | PROVISIONAL | — | 184 / 207 / 232 | 6.5 |
| d3-android-flagship | PROVISIONAL | — | 42 / 47 / 50 | 0.0 |
| d4-android-mid-kz | FAIL | not_completed | 293 / 327 / 360 | 0.0 |

### governor: budget, every night from scratch — gate FAIL, total 1852.5 night-min

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 37 / 38 / 40 | 0.5 |
| d2-iphone-older | PROVISIONAL | — | 184 / 204 / 228 | 5.5 |
| d3-android-flagship | PROVISIONAL | — | 42 / 47 / 50 | 0.0 |
| d4-android-mid-kz | FAIL | not_completed | 293 / 327 / 360 | 0.0 |

### governor: no budget — gate FAIL, total 1827.0 night-min

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 32 / 34 / 38 | 9.0 |
| d2-iphone-older | PROVISIONAL | overheat_consecutive | 188 / 190 / 231 | 60.5 |
| d3-android-flagship | PROVISIONAL | — | 40 / 44 / 50 | 0.0 |
| d4-android-mid-kz | FAIL | not_completed | 292 / 330 / 360 | 0.0 |

Tamper check (one sample's thermal state edited after signing): detected = True