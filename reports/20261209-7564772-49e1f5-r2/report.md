# run_id=20261209-7564772-49e1f5

[SIMULATION] synthetic signed logs, shipped criteria (status: proposal => never PASS). Not device data.

### governor: budget (ADR-0014) — gate FAIL

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 32 / 34 / 58 | 5.0 |
| d2-iphone-older | PROVISIONAL | — | 222 / 234 / 282 | 7.5 |
| d3-android-flagship | PROVISIONAL | battery_temp | 36 / 66 / 68 | 5.0 |
| d4-android-mid-kz | FAIL | battery_temp, not_completed | 326 / 360 / 360 | 8.5 |

### governor: no budget — gate PROVISIONAL

| device | verdict | reasons | night min/med/max | max hot run (min) |
|---|---|---|---|---|
| d1-iphone-flagship | PROVISIONAL | — | 32 / 34 / 38 | 9.0 |
| d2-iphone-older | PROVISIONAL | overheat_consecutive | 188 / 190 / 231 | 60.5 |
| d3-android-flagship | PROVISIONAL | battery_temp, overheat_consecutive | 36 / 40 / 44 | 13.5 |
| d4-android-mid-kz | PROVISIONAL | battery_temp, overheat_consecutive | 256 / 299 / 355 | 61.5 |

Tamper check (one sample's thermal state edited after signing): detected = True