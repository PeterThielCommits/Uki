# run_id=20261209-e821ca8-de6981

[SIMULATION] synthetic signed logs, shipped criteria (status: proposal => never PASS). Not device data.

### governor: budget (ADR-0014), carried across nights — gate PROVISIONAL, total 1770.5 night-min

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 34 / 35 / 39 | 1.0 |
| d2-iphone-older | PROVISIONAL | — | 184 / 204 / 228 | 6.5 |
| d3-android-flagship | PROVISIONAL | — | 39 / 42 / 47 | 0.0 |
| d4-android-mid-kz | PROVISIONAL | — | 272 / 303 / 341 | 0.0 |

### governor: budget, every night from scratch — gate PROVISIONAL, total 1770.5 night-min

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 34 / 35 / 39 | 1.0 |
| d2-iphone-older | PROVISIONAL | — | 184 / 204 / 228 | 5.5 |
| d3-android-flagship | PROVISIONAL | — | 39 / 42 / 47 | 0.0 |
| d4-android-mid-kz | PROVISIONAL | — | 272 / 303 / 341 | 0.0 |

### governor: no budget — gate PROVISIONAL, total 1754.0 night-min

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 32 / 34 / 38 | 9.0 |
| d2-iphone-older | PROVISIONAL | overheat_consecutive | 188 / 190 / 231 | 60.5 |
| d3-android-flagship | PROVISIONAL | — | 38 / 42 / 47 | 0.0 |
| d4-android-mid-kz | PROVISIONAL | — | 272 / 302 / 340 | 0.0 |

Tamper check (one sample's thermal state edited after signing): detected = True